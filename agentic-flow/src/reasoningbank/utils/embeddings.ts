/**
 * Embedding generation for semantic similarity.
 * Supports Voyage embeddings with local transformers.js and hash-based fallbacks.
 */

import { pipeline, env } from '@xenova/transformers';
import { loadConfig } from './config.js';

// Configure transformers.js to use WASM backend only (avoid ONNX runtime issues)
// The native ONNX runtime causes "DefaultLogger not registered" errors in Node.js
env.backends.onnx.wasm.proxy = false; // Disable ONNX runtime proxy
env.backends.onnx.wasm.numThreads = 1; // Single thread for stability

type EmbeddingInputType = 'document' | 'query';

let embeddingPipeline: any = null;
let embeddingPipelineModel: string | null = null;
let initializationPromise: Promise<void> | null = null;
const embeddingCache = new Map<string, Float32Array>();
const embeddingTimers = new Map<string, NodeJS.Timeout>();

function getEmbeddingSettings(): {
  provider: string;
  model: string;
  dimensions: number;
  cacheTtlSeconds: number;
} {
  const config = loadConfig();
  const provider = config?.embeddings?.provider || 'local';
  const model = config?.embeddings?.model || (provider === 'voyage' ? 'voyage-code-3' : 'Xenova/all-MiniLM-L6-v2');
  const dimensions = config?.embeddings?.dimensions || config?.embeddings?.dims || (provider === 'voyage' ? 2048 : 384);
  const cacheTtlSeconds = config?.embeddings?.cache_ttl_seconds || 3600;
  return { provider, model, dimensions, cacheTtlSeconds };
}

function clearCacheTimer(cacheKey: string): void {
  const existingTimer = embeddingTimers.get(cacheKey);
  if (existingTimer) {
    clearTimeout(existingTimer);
    embeddingTimers.delete(cacheKey);
  }
}

function scheduleCacheEviction(cacheKey: string, ttlSeconds: number): void {
  clearCacheTimer(cacheKey);
  const timerId = setTimeout(() => {
    embeddingCache.delete(cacheKey);
    embeddingTimers.delete(cacheKey);
  }, ttlSeconds * 1000);
  timerId.unref?.();
  embeddingTimers.set(cacheKey, timerId);
}

/**
 * Initialize the embedding pipeline (lazy load).
 * Uses promise-based initialization to avoid concurrent races.
 */
async function initializeEmbeddings(modelName: string): Promise<void> {
  if (embeddingPipeline && embeddingPipelineModel === modelName) {
    return;
  }

  if (initializationPromise && embeddingPipelineModel === modelName) {
    return initializationPromise;
  }

  if (embeddingPipelineModel !== modelName) {
    embeddingPipeline = null;
  }

  // Detect npx environment (known transformer initialization issues)
  const isNpxEnv = process.env.npm_lifecycle_event === 'npx' ||
                   process.env.npm_execpath?.includes('npx') ||
                   process.cwd().includes('/_npx/') ||
                   process.cwd().includes('\\_npx\\');

  if (isNpxEnv && !process.env.FORCE_TRANSFORMERS) {
    console.log('[Embeddings] NPX environment detected - using hash-based embeddings');
    console.log('[Embeddings] For semantic search, install globally: npm install -g claude-flow');
    return;
  }

  initializationPromise = (async () => {
    console.log(`[Embeddings] Initializing local embedding model (${modelName})...`);
    console.log('[Embeddings] First run will download ~23MB model...');

    try {
      embeddingPipeline = await pipeline(
        'feature-extraction',
        modelName,
        { quantized: true }
      );
      embeddingPipelineModel = modelName;
      console.log('[Embeddings] Local model ready!');
    } catch (error: any) {
      console.error('[Embeddings] Failed to initialize:', error?.message || error);
      console.warn('[Embeddings] Falling back to hash-based embeddings');
      embeddingPipeline = null;
      embeddingPipelineModel = null;
    } finally {
      initializationPromise = null;
    }
  })();

  return initializationPromise;
}

async function fetchVoyageEmbeddings(
  input: string[],
  inputType: EmbeddingInputType,
  model: string,
  dimensions: number,
): Promise<Float32Array[]> {
  const apiKey = process.env.VOYAGE_API_KEY;
  if (!apiKey) {
    throw new Error('VOYAGE_API_KEY is not set');
  }

  const response = await fetch('https://api.voyageai.com/v1/embeddings', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      input,
      model,
      input_type: inputType || undefined,
      output_dimension: dimensions,
      output_dtype: 'float',
      truncation: true,
    }),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`Voyage API error (${response.status}): ${errorText}`);
  }

  const data = await response.json() as { data: Array<{ embedding: number[] }> };
  return data.data.map(item => new Float32Array(item.embedding));
}

/**
 * Compute embedding for text using the configured provider.
 */
export async function computeEmbedding(
  text: string,
  inputType: EmbeddingInputType = 'document',
): Promise<Float32Array> {
  const { provider, model, dimensions, cacheTtlSeconds } = getEmbeddingSettings();

  const cacheKey = `${provider}:${model}:${dimensions}:${inputType}:${text}`;
  if (embeddingCache.has(cacheKey)) {
    return embeddingCache.get(cacheKey)!;
  }

  let embedding: Float32Array;

  if (provider === 'voyage') {
    try {
      [embedding] = await fetchVoyageEmbeddings([text], inputType, model, dimensions);
    } catch (error: any) {
      console.error('[Embeddings] Voyage generation failed:', error?.message || error);
      embedding = hashEmbed(text, dimensions);
    }
  } else {
    await initializeEmbeddings(model);

    if (embeddingPipeline) {
      try {
        const output = await embeddingPipeline(text, {
          pooling: 'mean',
          normalize: true,
        });
        embedding = new Float32Array(output.data);
      } catch (error: any) {
        console.error('[Embeddings] Generation failed:', error?.message || error);
        embedding = hashEmbed(text, dimensions);
      }
    } else {
      embedding = hashEmbed(text, dimensions);
    }
  }

  if (embeddingCache.size >= 1000 && !embeddingCache.has(cacheKey)) {
    const firstKey = embeddingCache.keys().next().value;
    if (firstKey) {
      embeddingCache.delete(firstKey);
      clearCacheTimer(firstKey);
    }
  }

  embeddingCache.set(cacheKey, embedding);
  scheduleCacheEviction(cacheKey, cacheTtlSeconds);

  return embedding;
}

/**
 * Batch compute embeddings (more efficient).
 */
export async function computeEmbeddingBatch(
  texts: string[],
  inputType: EmbeddingInputType = 'document',
): Promise<Float32Array[]> {
  const { provider, model, dimensions, cacheTtlSeconds } = getEmbeddingSettings();

  if (provider === 'voyage') {
    const uncachedTexts: string[] = [];
    const uncachedIndexes: number[] = [];
    const results = new Array<Float32Array>(texts.length);

    for (let index = 0; index < texts.length; index++) {
      const text = texts[index];
      const cacheKey = `${provider}:${model}:${dimensions}:${inputType}:${text}`;
      if (embeddingCache.has(cacheKey)) {
        results[index] = embeddingCache.get(cacheKey)!;
      } else {
        uncachedTexts.push(text);
        uncachedIndexes.push(index);
      }
    }

    if (uncachedTexts.length > 0) {
      const embeddings = await fetchVoyageEmbeddings(uncachedTexts, inputType, model, dimensions);
      embeddings.forEach((embedding, batchIndex) => {
        const resultIndex = uncachedIndexes[batchIndex];
        const text = texts[resultIndex];
        const cacheKey = `${provider}:${model}:${dimensions}:${inputType}:${text}`;
        results[resultIndex] = embedding;
        embeddingCache.set(cacheKey, embedding);
        scheduleCacheEviction(cacheKey, cacheTtlSeconds);
      });
    }

    return results;
  }

  return Promise.all(texts.map(text => computeEmbedding(text, inputType)));
}

/**
 * Get embedding dimensions.
 */
export function getEmbeddingDimensions(): number {
  const { provider, dimensions } = getEmbeddingSettings();
  return provider === 'voyage' ? dimensions : 384;
}

/**
 * Deterministic hash-based embedding (fallback)
 */
function hashEmbed(text: string, dims: number): Float32Array {
  const hash = simpleHash(text);
  const vec = new Float32Array(dims);

  // Generate deterministic pseudo-random vector from hash
  for (let i = 0; i < dims; i++) {
    vec[i] = Math.sin(hash * (i + 1) * 0.01) + Math.cos(hash * i * 0.02);
  }

  return normalize(vec);
}

/**
 * Simple string hash function
 */
function simpleHash(str: string): number {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    hash = ((hash << 5) - hash) + str.charCodeAt(i);
    hash |= 0;
  }
  return Math.abs(hash);
}

/**
 * Normalize vector to unit length
 */
function normalize(vec: Float32Array): Float32Array {
  let mag = 0;
  for (let i = 0; i < vec.length; i++) {
    mag += vec[i] * vec[i];
  }
  mag = Math.sqrt(mag);

  if (mag === 0) return vec;

  for (let i = 0; i < vec.length; i++) {
    vec[i] /= mag;
  }
  return vec;
}

/**
 * Clear embedding cache
 * Also clear tracked TTL timers.
 */
export function clearEmbeddingCache(): void {
  for (const timer of embeddingTimers.values()) {
    clearTimeout(timer);
  }
  embeddingTimers.clear();
  embeddingCache.clear();
}
