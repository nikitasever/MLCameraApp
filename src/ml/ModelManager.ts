import { loadTensorflowModel, TensorflowModel } from 'react-native-fast-tflite';

let objectModel: TensorflowModel | null = null;

export async function loadObjectDetectionModel(): Promise<TensorflowModel> {
  if (objectModel) return objectModel;

  objectModel = await loadTensorflowModel(
    require('../../assets/models/ssd_mobilenet.tflite'),
    'default',
  );

  return objectModel;
}

export function getObjectModel(): TensorflowModel | null {
  return objectModel;
}

export async function releaseModels(): Promise<void> {
  if (objectModel) {
    objectModel.delete();
    objectModel = null;
  }
}
