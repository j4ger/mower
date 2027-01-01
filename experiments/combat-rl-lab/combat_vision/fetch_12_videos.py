import concurrent.futures, os, subprocess, sys

MVE_DIR = "<SCRATCH_DIR>/combat_vision_mve"
VID_DIR = os.path.join(MVE_DIR, "videos")

QUERIES = [
    ("SV-7", "Arknights SV-7 clear low rarity"),
    ("SN-7", "Arknights SN-7 clear low rarity"),
    ("6-16", "Arknights 6-16 clear low rarity"),
    ("JT8-2", "Arknights JT8-2 clear low rarity"),
    ("7-18", "Arknights 7-18 clear Surtr OR low rarity"),
    ("RI-8", "Arknights RI-8 clear low rarity"),
    ("TW-8", "Arknights TW-8 clear low rarity"),
    ("WR-8", "Arknights WR-8 clear low rarity"),
    ("AP-5", "Arknights AP-5 clear low rarity"),
    ("LS-6", "Arknights LS-6 clear low rarity"),
    ("CE-6", "Arknights CE-6 clear low rarity"),
    ("CA-4", "Arknights CA-4 clear low rarity"),
]

env = os.environ.copy()
env["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-bundle.crt"

def fetch_one(item):
    stage, query = item
    out_mp4 = os.path.join(VID_DIR, f"{stage}.mp4")
    if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 2_000_000:
        return (stage, "CACHED", os.path.getsize(out_mp4))
    # Search top 5 and pick first video between 90s and 420s
    r = subprocess.run(
        ["uvx", "yt-dlp", "--flat-playlist", "--print", "%(id)s|%(duration)s|%(title)s", f"ytsearch5:{query}"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    vid_id = None
    title = ""
    for line in (r.stdout or "").splitlines():
        parts = line.split("|", 2)
        if len(parts) < 3:
            continue
        cid, dur_s, ttl = parts
        try:
            dur = float(dur_s)
        except Exception:
            continue
        if 80 <= dur <= 450:
            vid_id, title = cid.strip(), ttl.strip()
            break
    if not vid_id:
        return (stage, "NO_MATCH", 0)
    cmd = [
        "uvx", "yt-dlp",
        "-f", "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/18",
        "--no-playlist",
        "-o", os.path.join(VID_DIR, f"{stage}.%(ext)s"),
        f"https://www.youtube.com/watch?v={vid_id}",
    ]
    d = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=240)
    if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 1_000_000:
        return (stage, f"OK({vid_id}: {title[:36]})", os.path.getsize(out_mp4))
    return (stage, f"FAIL(rc={d.returncode}): {(d.stderr or '')[-120:]}", 0)

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for st, status, sz in ex.map(fetch_one, QUERIES):
        print(f"[{st:5s}] {status} | {sz/1e6:.1f} MB", flush=True)
