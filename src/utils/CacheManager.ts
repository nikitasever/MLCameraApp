import RNFS from 'react-native-fs';

/** Delete a temporary photo (file:// URI or plain path). Never throws. */
export async function deleteTempPhoto(uri: string): Promise<void> {
  try {
    const path = uri.replace(/^file:\/\//, '');
    if (await RNFS.exists(path)) {
      await RNFS.unlink(path);
    }
  } catch {
    // best effort
  }
}
