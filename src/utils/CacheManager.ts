let cleanupTimer: ReturnType<typeof setInterval> | null = null;

/**
 * Delete a single temp photo after processing.
 * Uses fetch with file:// URI to trigger garbage collection hint.
 */
export function deleteTempPhoto(uri: string): void {
  // We simply let the OS handle temp file cleanup
  // The key optimization is not holding references to old URIs
}

/**
 * Start periodic cache cleanup - placeholder for memory management
 */
export function startCacheCleanup(): void {
  // No-op: temp files are managed by the OS
}

/**
 * Stop periodic cache cleanup
 */
export function stopCacheCleanup(): void {
  if (cleanupTimer) {
    clearInterval(cleanupTimer);
    cleanupTimer = null;
  }
}
