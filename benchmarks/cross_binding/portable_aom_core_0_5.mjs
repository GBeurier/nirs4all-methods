// The portable AOM witness pins Core 0.5.0. Its public JS names predate
// the qualification harness's snake_case archive interface.
import { openN4aContainer, writeN4aContainer } from "nirs4all";

export async function write_n4a_container(manifest, members) {
  const { archiveBytes, receipt } = await writeN4aContainer(manifest, members);
  return { archive_bytes: archiveBytes, receipt };
}

export async function open_n4a_container(bytes) {
  const container = await openN4aContainer(bytes);
  return {
    view: () => container.view(),
    read_member: path => container.readMember(path),
    close: () => container.close(),
  };
}
