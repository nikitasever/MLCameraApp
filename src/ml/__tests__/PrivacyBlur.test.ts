import { beforeEach, describe, expect, it, jest } from '@jest/globals';
import { blurPrivateImage } from '../PrivacyBlur';
import { detectFaces } from '../FaceDetector';
import { recognizeText } from '../TextRecognizer';
import { censorAndSaveImage } from '../../utils/ImageTools';

jest.mock('../FaceDetector', () => ({ detectFaces: jest.fn() }));
jest.mock('../TextRecognizer', () => ({ recognizeText: jest.fn() }));
jest.mock('../../utils/ImageTools', () => ({ censorAndSaveImage: jest.fn() }));

const faces = jest.mocked(detectFaces);
const texts = jest.mocked(recognizeText);
const save = jest.mocked(censorAndSaveImage);
const faceBox = { x: 10, y: 20, width: 100, height: 120 };
const plateBox = { x: 200, y: 150, width: 90, height: 30 };
const face = { id: 'face', boundingBox: faceBox };
const plate = { id: 'plate', text: 'ABC-123', boundingBox: plateBox, isLicensePlate: true };

beforeEach(() => {
  faces.mockReset().mockResolvedValue([face]);
  texts.mockReset().mockResolvedValue([plate]);
  save.mockReset().mockResolvedValue({ uri: 'preview', galleryUri: 'gallery', fileName: 'out.jpg' });
});

describe('Privacy Blur fail-closed export', () => {
  it.each(['blur', 'pixel'] as const)('saves all face and plate boxes only after both detectors succeed (%s)', async (style) => {
    texts.mockResolvedValue([plate, { ...plate, id: 'text', isLicensePlate: false }]);
    const result = await blurPrivateImage('original', style);
    expect(faces).toHaveBeenCalledWith('original', false);
    expect(texts).toHaveBeenCalledWith('original');
    expect(save).toHaveBeenCalledWith('original', [faceBox, plateBox], style);
    expect(result).toMatchObject({ faceCount: 1, plateCount: 1, uri: 'preview' });
  });

  it('never saves if face detection fails even when a plate is found', async () => {
    faces.mockRejectedValue(new Error('face model unavailable'));
    await expect(blurPrivateImage('original', 'blur')).rejects.toThrow('face model unavailable');
    expect(save).not.toHaveBeenCalled();
  });

  it('never saves if OCR fails even when faces are found', async () => {
    texts.mockRejectedValue(new Error('OCR unavailable'));
    await expect(blurPrivateImage('original', 'blur')).rejects.toThrow('OCR unavailable');
    expect(save).not.toHaveBeenCalled();
  });

  it('never saves if both detectors fail', async () => {
    faces.mockRejectedValue(new Error('faces'));
    texts.mockRejectedValue(new Error('OCR'));
    await expect(blurPrivateImage('original', 'pixel')).rejects.toThrow();
    expect(save).not.toHaveBeenCalled();
  });

  it('returns no detections only after both detectors succeed', async () => {
    faces.mockResolvedValue([]);
    texts.mockResolvedValue([]);
    await expect(blurPrivateImage('original', 'blur')).resolves.toBeNull();
    expect(save).not.toHaveBeenCalled();
  });

  it('supports face-only and plate-only photos', async () => {
    texts.mockResolvedValue([]);
    await expect(blurPrivateImage('face-only', 'blur')).resolves.toMatchObject({ faceCount: 1, plateCount: 0 });
    faces.mockResolvedValue([]);
    texts.mockResolvedValue([plate]);
    await expect(blurPrivateImage('plate-only', 'blur')).resolves.toMatchObject({ faceCount: 0, plateCount: 1 });
  });

  it('does not start saving while a detector is still pending', async () => {
    let finish!: (value: Awaited<ReturnType<typeof recognizeText>>) => void;
    texts.mockReturnValue(new Promise((resolve) => { finish = resolve; }));
    const request = blurPrivateImage('original', 'blur');
    await Promise.resolve();
    expect(save).not.toHaveBeenCalled();
    finish([plate]);
    await request;
    expect(save).toHaveBeenCalledTimes(1);
  });

  it.each([NaN, Infinity, 0, -1])('rejects unsafe box dimensions (%s)', async (width) => {
    faces.mockResolvedValue([{ ...face, boundingBox: { ...faceBox, width } }]);
    await expect(blurPrivateImage('original', 'blur')).rejects.toThrow('coordinates');
    expect(save).not.toHaveBeenCalled();
  });

  it('propagates save failures instead of reporting success', async () => {
    save.mockRejectedValue(new Error('disk full'));
    await expect(blurPrivateImage('original', 'blur')).rejects.toThrow('disk full');
  });
});
