from sqlmodel import SQLModel, create_engine, Session
from .settings import SQLITE_PATH

engine = create_engine(f"sqlite:///{SQLITE_PATH}", echo=False)

def init_db() -> None:
    SQLModel.metadata.create_all(engine)

def get_session() -> Session:
    return Session(engine)
