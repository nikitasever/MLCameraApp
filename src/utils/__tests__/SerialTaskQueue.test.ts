import { describe, expect, it, jest } from '@jest/globals';
import { SerialTaskQueue } from '../SerialTaskQueue';

describe('serialized camera captures', () => {
  it('waits for a live capture before starting a freeze or Analyze capture', async () => {
    const queue = new SerialTaskQueue();
    let finishLive!: (value: string) => void;
    const liveCapture = jest.fn(() => new Promise<string>((resolve) => { finishLive = resolve; }));
    const freezeCapture = jest.fn(async () => 'frozen-photo');
    const analyzeCapture = jest.fn(async () => 'analyze-photo');
    const live = queue.run(liveCapture);
    const frozen = queue.run(freezeCapture);
    const analyze = queue.run(analyzeCapture);
    await Promise.resolve();
    expect(liveCapture).toHaveBeenCalledTimes(1);
    expect(freezeCapture).not.toHaveBeenCalled();
    expect(analyzeCapture).not.toHaveBeenCalled();
    finishLive('live-photo');
    await expect(live).resolves.toBe('live-photo');
    await expect(frozen).resolves.toBe('frozen-photo');
    await expect(analyze).resolves.toBe('analyze-photo');
    expect(freezeCapture).toHaveBeenCalledTimes(1);
  });

  it('continues after a camera capture fails', async () => {
    const queue = new SerialTaskQueue();
    const failed = queue.run(async () => { throw new Error('Camera reconfigured'); });
    const next = queue.run(async () => 'recovered');
    await expect(failed).rejects.toThrow('Camera reconfigured');
    await expect(next).resolves.toBe('recovered');
  });
});
