import pytest
from fastapi.testclient import TestClient

from main import app, hash_password
from db import Base, engine, SessionLocal
from models import User

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


def create_user_in_db(username: str, password: str, roles: list[str]) -> None:
    db = SessionLocal()
    user = User(
        username=username,
        password_hash=hash_password(password),
        roles=",".join(roles),
    )
    db.add(user)
    db.commit()
    db.close()


def get_token_for(username: str, password: str) -> str:
    response = client.post(
        "/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200
    return response.json()["access_token"]


def test_login_success():
    create_user_in_db("admin", "admin123", ["ROLE_ADMIN"])
    response = client.post(
        "/login",
        json={"username": "admin", "password": "admin123"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


def test_login_invalid_password():
    create_user_in_db("admin", "admin123", ["ROLE_ADMIN"])
    response = client.post(
        "/login",
        json={"username": "admin", "password": "wrong"},
    )
    assert response.status_code == 401


def test_login_unknown_user():
    response = client.post(
        "/login",
        json={"username": "no_such_user", "password": "whatever"},
    )
    assert response.status_code == 401


def test_create_user_as_admin():
    create_user_in_db("admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for("admin", "admin123")

    response = client.post(
        "/users",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "user1",
            "password": "pass1",
            "roles": ["ROLE_USER"],
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["username"] == "user1"
    assert "ROLE_USER" in body["roles"]


def test_create_user_without_admin_role():
    create_user_in_db("user", "pass", ["ROLE_USER"])
    token = get_token_for("user", "pass")

    response = client.post(
        "/users",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "another",
            "password": "pass2",
            "roles": ["ROLE_USER"],
        },
    )

    assert response.status_code == 403


def test_user_details_with_valid_token():
    create_user_in_db("admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for("admin", "admin123")

    response = client.get(
        "/user_details",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["username"] == "admin"
    assert "ROLE_ADMIN" in data["roles"]


def test_user_details_without_token():
    response = client.get("/user_details")
    assert response.status_code in (401, 403)


def test_movies_requires_token():
    response = client.get("/movies")
    assert response.status_code in (401, 403)


def test_movies_with_valid_token():
    create_user_in_db("user", "pass", ["ROLE_USER"])
    token = get_token_for("user", "pass")

    response = client.get(
        "/movies",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert isinstance(response.json(), list)
