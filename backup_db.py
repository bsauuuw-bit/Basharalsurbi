import shutil
import sqlite3
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
STORAGE_DIR = PROJECT_DIR / "storage"
BACKUP_DIR = STORAGE_DIR / "backups"
MAX_BACKUPS_TO_KEEP = 10


def find_database_file() -> Path:
    """البحث عن ملف قاعدة بيانات SQLite داخل مجلد storage."""
    if not STORAGE_DIR.exists():
        raise FileNotFoundError(f"مجلد التخزين غير موجود: {STORAGE_DIR}")

    candidates = [
        p for p in STORAGE_DIR.glob("*.db")
        if p.is_file() and not p.name.endswith("-journal") and not p.name.endswith("-wal")
    ]
    if not candidates:
        raise FileNotFoundError(f"لم يتم العثور على ملف قاعدة بيانات (.db) في: {STORAGE_DIR}")

    # اختيار الأحدث تعديلاً إذا وُجد أكثر من ملف
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def prune_old_backups(backup_dir: Path, keep: int = MAX_BACKUPS_TO_KEEP) -> None:
    """حذف النسخ الاحتياطية الأقدم والاحتفاظ بأحدث keep نسخة."""
    backups = sorted(
        [p for p in backup_dir.glob("*.db") if p.is_file()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_file in backups[keep:]:
        old_file.unlink(missing_ok=True)


def create_backup() -> Path:
    """إنشاء نسخة احتياطية آمنة من قاعدة بيانات SQLite."""
    source_db = find_database_file()
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_db = BACKUP_DIR / f"{source_db.stem}_backup_{timestamp}.db"

    try:
        with sqlite3.connect(str(source_db)) as src_conn, sqlite3.connect(str(target_db)) as dst_conn:
            src_conn.backup(dst_conn)
    except sqlite3.Error:
        shutil.copy2(source_db, target_db)

    prune_old_backups(BACKUP_DIR, MAX_BACKUPS_TO_KEEP)
    return target_db


if __name__ == "__main__":
    created_path = create_backup()
    print(f"تم إنشاء النسخة الاحتياطية بنجاح: {created_path}")