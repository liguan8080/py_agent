"""hello 表的 SQLAlchemy 增删改查。"""

from __future__ import annotations

from sqlalchemy import Integer, String, create_engine, delete, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

import os

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "mysql+pymysql://root@127.0.0.1:3306/py_agent?charset=utf8mb4",
)

engine = create_engine(DATABASE_URL, echo=False, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class Hello(Base):
    __tablename__ = "hello"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    msg: Mapped[str] = mapped_column(String(100), nullable=False)

    def __repr__(self) -> str:
        return f"Hello(id={self.id}, msg={self.msg!r})"


def init_table() -> None:
    """确保 hello 表存在。"""
    Base.metadata.create_all(bind=engine)


def create_hello(msg: str) -> Hello:
    """增：插入一条记录，返回对象（含自增 id）。"""
    with SessionLocal() as session:
        row = Hello(msg=msg)
        session.add(row)
        session.commit()
        session.refresh(row)
        return Hello(id=row.id, msg=row.msg)


def get_hello(hello_id: int) -> Hello | None:
    """查：按 id 查询单条。"""
    with SessionLocal() as session:
        return session.get(Hello, hello_id)


def list_hellos() -> list[Hello]:
    """查：查询全部。"""
    with SessionLocal() as session:
        rows = session.scalars(select(Hello).order_by(Hello.id)).all()
        # 脱离 session 后仍可访问字段
        return [Hello(id=r.id, msg=r.msg) for r in rows]


def update_hello(hello_id: int, msg: str) -> bool:
    """改：按 id 更新 msg，成功返回 True。"""
    with SessionLocal() as session:
        result = session.execute(
            update(Hello).where(Hello.id == hello_id).values(msg=msg)
        )
        session.commit()
        return result.rowcount > 0


def delete_hello(hello_id: int) -> bool:
    """删：按 id 删除，成功返回 True。"""
    with SessionLocal() as session:
        result = session.execute(delete(Hello).where(Hello.id == hello_id))
        session.commit()
        return result.rowcount > 0


if __name__ == "__main__":
    init_table()

    print("=== 增 ===")
    a = create_hello("第一条消息")
    b = create_hello("第二条消息")
    print(a, b)

    print("=== 查全部 ===")
    for item in list_hellos():
        print(item)

    print("=== 查单条 ===")
    print(get_hello(a.id))

    print("=== 改 ===")
    print("updated:", update_hello(a.id, "第一条消息(已修改)"))
    print(get_hello(a.id))

    print("=== 删 ===")
    print("deleted:", delete_hello(b.id))
    print("剩余:", list_hellos())
