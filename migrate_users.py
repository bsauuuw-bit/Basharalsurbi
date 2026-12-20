import sqlite3
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "storage" / "bashar_ai.db"


def table_exists(cur: sqlite3.Cursor, table_name: str) -> bool:
    cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    )
    return cur.fetchone() is not None


def main() -> None:
    if not DB_PATH.exists():
        print(f"قاعدة البيانات غير موجودة بعد: {DB_PATH}")
        return

    conn = sqlite3.connect(str(DB_PATH))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")

        if not table_exists(cur, "conversations"):
            print("جدول conversations غير موجود بعد.")
            return

        cur.execute("PRAGMA table_info(conversations)")
        columns = {row[1] for row in cur.fetchall()}

        if "user_id" not in columns:
            cur.execute(
                "ALTER TABLE conversations ADD COLUMN user_id INTEGER REFERENCES users(id)"
            )
            print("تمت إضافة العمود user_id إلى جدول conversations.")
        else:
            print("العمود user_id موجود مسبقاً.")

        cur.execute(
            "CREATE INDEX IF NOT EXISTS ix_conversations_user_id ON conversations (user_id)"
        )

        # إذا كان هناك مستخدم مسجل، أسند المحادثات القديمة غير المربوطة إليه
        if table_exists(cur, "users"):
            cur.execute("SELECT id FROM users ORDER BY id ASC LIMIT 1")
            first_user = cur.fetchone()
            if first_user:
                first_user_id = first_user[0]
                cur.execute(
                    "UPDATE conversations SET user_id = ? WHERE user_id IS NULL",
                    (first_user_id,),
                )
                print(f"تم ربط المحادثات القديمة بالمستخدم رقم {first_user_id}.")
            else:
                print("لا يوجد مستخدمون بعد؛ ستُربط المحادثات القديمة بأول حساب تسجله.")
        else:
            print("جدول users غير موجود بعد؛ شغّل التطبيق مرة لإنشائه ثم أعد تشغيل الترحيل.")

        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    main()