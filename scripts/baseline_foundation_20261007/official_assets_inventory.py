"""Read only ZIP central-directory metadata; do not download benchmark images."""
import io
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/baseline_foundation_20261007/asset_inventory"
URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"

def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=30) as response:
        headers = dict(response.headers)
        size = int(response.headers["Content-Length"])
        etag = response.headers.get("ETag")
    downloaded = 0
    def part(start, end):
        nonlocal downloaded
        request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}", "If-Match": etag})
        with urllib.request.urlopen(request, timeout=40) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                raise ValueError("Server did not honor exact bounded range")
            data = response.read(end - start + 2)
        if len(data) != end - start + 1:
            raise ValueError("Range length differs")
        downloaded += len(data)
        if downloaded > 4 * 1024 * 1024:
            raise ValueError("Metadata-only 4MiB limit")
        return data
    tail = part(max(0, size - 131072), size - 1)
    index = tail.rfind(b"PK\x05\x06")
    if index < 0:
        raise ValueError("ZIP EOCD missing")
    fields = struct.unpack_from("<4s4H2LH", tail, index)
    count, cd_size, cd_offset = fields[4:7]
    if cd_offset == 0xffffffff or cd_size == 0xffffffff or count == 0xffff:
        locator = tail[index - 20:index]
        signature, disk, zip64_offset, disks = struct.unpack("<4sLQL", locator)
        assert signature == b"PK\x06\x07" and disk == 0 and disks == 1
        z = part(zip64_offset, zip64_offset + 55)
        signature, record_size, made, need, disk, disk_cd, entries_disk, count, cd_size, cd_offset = struct.unpack("<4sQ2H2L4Q", z)
        assert signature == b"PK\x06\x06" and disk == 0 and disk_cd == 0
    if cd_size > 3 * 1024 * 1024:
        raise ValueError("Central directory exceeds metadata allowance")
    central = part(cd_offset, cd_offset + cd_size - 1)
    stream = io.BytesIO(central + struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, count, count, cd_size, 0, 0))
    # Central directory contains Zip64 member offsets; reading metadata requires no image data.
    archive = zipfile.ZipFile(stream)
    rows = [{"name": x.filename, "compressed_bytes": x.compress_size, "bytes": x.file_size,
             "header_offset": x.header_offset, "crc32": x.CRC, "compression": x.compress_type}
            for x in archive.infolist() if not x.is_dir()]
    proposals = []
    for scene in ["room", "garden", "bicycle", "bonsai"]:
        for image_dir in ["images", "images_2", "images_4", "images_8"]:
            subset = [x for x in rows if x["name"].startswith(scene + "/" + image_dir + "/") or x["name"].startswith(scene + "/sparse/0/")]
            proposals.append({"scene": scene, "image_dir": image_dir, "members": len(subset),
                "compressed_bytes": sum(x["compressed_bytes"] for x in subset), "uncompressed_bytes": sum(x["bytes"] for x in subset),
                "image_count": sum(x["name"].startswith(scene + "/" + image_dir + "/") for x in subset)})
    OUT.mkdir(parents=True)
    result = {"metadata_only": True, "downloaded_bytes": downloaded, "url": URL, "size": size, "etag": etag,
        "headers": headers, "checked_utc": datetime.now(timezone.utc).isoformat(), "members": rows, "proposals": proposals}
    with (OUT / "mipnerf360_zip_index.json").open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps({"metadata_bytes": downloaded, "proposals": proposals}))

if __name__ == "__main__":
    main()
