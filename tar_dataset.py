import csv
import io
import os
import tarfile
from collections import defaultdict

from PIL import Image
from torch.utils.data import Dataset


def _norm_source(value):
    """Match the source-ID normalization used when creating the exclusion list."""
    return (value or "").strip().replace(",", "_")


def _norm_member(value):
    """Normalize tar member paths for comparisons without changing their names."""
    value = (value or "").replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    return value


class MultiTarDataset(Dataset):
    def __init__(
        self,
        tar_paths,
        transform=None,
        *,
        manifest_path,
        split,
        exclude_source_ids_file=None,
    ):
        if not manifest_path:
            raise ValueError("manifest_path is required")
        if not split:
            raise ValueError("split must be 'train' or 'val'")

        split = split.strip().lower()
        if split == "validation":
            split = "val"
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")

        self.tar_paths = [
            os.path.realpath(os.path.expanduser(path))
            for path in tar_paths
        ]
        self.transform = transform
        self.samples = []
        self.tar_handles = None

        excluded_ids = set()
        if exclude_source_ids_file:
            with open(exclude_source_ids_file, encoding="utf-8-sig") as f:
                excluded_ids = {
                    _norm_source(line)
                    for line in f
                    if line.strip()
                }
            if not excluded_ids:
                raise ValueError(
                    f"Exclusion file is empty: {exclude_source_ids_file}"
                )

        required_columns = {
            "split",
            "archive_index",
            "archive_path",
            "member_name",
            "source_id",
            "group_id",
        }

        manifest_archives = {}
        allowed_members = defaultdict(set)
        all_source_splits = defaultdict(set)
        all_group_splits = defaultdict(set)
        seen_manifest_members = set()

        with open(manifest_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            actual_columns = set(reader.fieldnames or [])
            missing_columns = required_columns - actual_columns
            if missing_columns:
                raise ValueError(
                    f"Manifest is missing columns: {sorted(missing_columns)}"
                )

            for row in reader:
                row_split = row["split"].strip().lower()
                if row_split == "validation":
                    row_split = "val"
                if row_split not in {"train", "val"}:
                    raise ValueError(f"Unexpected split value: {row['split']!r}")

                tar_idx = int(row["archive_index"])
                if tar_idx < 0 or tar_idx >= len(self.tar_paths):
                    raise ValueError(f"Invalid archive_index: {tar_idx}")

                archive_path = os.path.realpath(
                    os.path.expanduser(row["archive_path"])
                )
                prior_path = manifest_archives.setdefault(tar_idx, archive_path)
                if prior_path != archive_path:
                    raise ValueError(
                        f"Multiple archive paths recorded for index {tar_idx}"
                    )

                source_id = _norm_source(row["source_id"])
                group_id = (row["group_id"] or "").strip()

                if source_id in excluded_ids:
                    raise ValueError(
                        f"Excluded source ID remains in clean manifest: {source_id}"
                    )

                all_source_splits[source_id].add(row_split)
                if group_id:
                    all_group_splits[group_id].add(row_split)

                member_name = _norm_member(row["member_name"])
                record_key = (tar_idx, member_name)
                if record_key in seen_manifest_members:
                    raise ValueError(
                        f"Duplicate member in manifest: archive {tar_idx}, "
                        f"{member_name}"
                    )
                seen_manifest_members.add(record_key)

                if row_split == split:
                    allowed_members[tar_idx].add(member_name)

        crossed_sources = [
            source_id for source_id, splits in all_source_splits.items()
            if len(splits) > 1
        ]
        if crossed_sources:
            raise ValueError(
                "A source_id appears in both train and val; examples: "
                f"{crossed_sources[:10]}"
            )

        crossed_groups = [
            group_id for group_id, splits in all_group_splits.items()
            if len(splits) > 1
        ]
        if crossed_groups:
            raise ValueError(
                "A group_id appears in both train and val; examples: "
                f"{crossed_groups[:10]}"
            )

        if set(manifest_archives) != set(range(len(self.tar_paths))):
            raise ValueError(
                "Manifest archive indices do not match the supplied tar paths."
            )

        for tar_idx, path in enumerate(self.tar_paths):
            if manifest_archives[tar_idx] != path:
                raise ValueError(
                    f"Tar order/path mismatch at index {tar_idx}:\n"
                    f"  tar_paths: {path}\n"
                    f"  manifest:  {manifest_archives[tar_idx]}"
                )

        expected_total = sum(len(names) for names in allowed_members.values())
        if expected_total == 0:
            raise ValueError(f"No manifest members found for split {split!r}")

        found_members = defaultdict(set)

        for tar_idx, path in enumerate(self.tar_paths):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Tar file not found: {path}")

            print(f"Indexing {split} members in: {os.path.basename(path)}")
            with tarfile.open(path, "r") as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    if not member.name.lower().endswith((".png", ".jpg", ".jpeg")):
                        continue

                    normalized_name = _norm_member(member.name)
                    if normalized_name not in allowed_members[tar_idx]:
                        continue

                    if normalized_name in found_members[tar_idx]:
                        raise ValueError(
                            f"Duplicate tar member: archive {tar_idx}, "
                            f"{normalized_name}"
                        )

                    found_members[tar_idx].add(normalized_name)
                    self.samples.append((tar_idx, member.name))

        missing_members = {
            (tar_idx, member_name)
            for tar_idx, names in allowed_members.items()
            for member_name in names - found_members[tar_idx]
        }
        if missing_members:
            raise ValueError(
                f"{len(missing_members)} manifest members were not found in the "
                f"tar files. Examples: {list(missing_members)[:10]}"
            )

        print(f"Split: {split}")
        print(f"Indexed images: {len(self.samples):,}")
        print(f"Excluded source IDs checked: {len(excluded_ids)}")

    def _init_handles(self):
        if self.tar_handles is None:
            self.tar_handles = [
                tarfile.open(path, "r")
                for path in self.tar_paths
            ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        self._init_handles()
        tar_idx, member_name = self.samples[idx]

        file_obj = self.tar_handles[tar_idx].extractfile(member_name)
        if file_obj is None:
            raise OSError(f"Could not read tar member: {member_name}")

        with file_obj:
            image_bytes = file_obj.read()

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, 0