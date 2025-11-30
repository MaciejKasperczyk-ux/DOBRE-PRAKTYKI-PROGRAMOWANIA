import pytest

from models import Movie, User
from main import hash_password


def _clear_movies_table(db_session):
    db_session.query(Movie).delete()
    db_session.commit()


def create_user_in_db(db_session, username: str, password: str, roles: list[str]):
    existing = db_session.query(User).filter(User.username == username).first()
    if existing:
        return existing

    user = User(
        username=username,
        password_hash=hash_password(password),
        roles=",".join(roles),
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user


def get_token_for(client, username: str, password: str) -> str:
    response = client.post(
        "/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200
    return response.json()["access_token"]


def test_get_movies_list(client, db_session):
    _clear_movies_table(db_session)

    create_user_in_db(db_session, "admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for(client, "admin", "admin123")

    movie_1 = {"movieId": 101, "title": "Test Movie 1", "genres": "Drama"}
    movie_2 = {"movieId": 102, "title": "Test Movie 2", "genres": "Action"}

    r1 = client.post(
        "/movies",
        json=movie_1,
        headers={"Authorization": f"Bearer {token}"},
    )
    r2 = client.post(
        "/movies",
        json=movie_2,
        headers={"Authorization": f"Bearer {token}"},
    )

    assert r1.status_code == 201
    assert r2.status_code == 201

    response = client.get(
        "/movies",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2


def test_get_movie_existing(client, db_session):
    _clear_movies_table(db_session)

    create_user_in_db(db_session, "admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for(client, "admin", "admin123")

    movie = Movie(movieId=200, title="Existing Movie", genres="Comedy")
    db_session.add(movie)
    db_session.commit()

    response = client.get(
        "/movies/200",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["movieId"] == 200
    assert data["title"] == "Existing Movie"
    assert data["genres"] == "Comedy"


def test_get_movie_not_found(client, db_session):
    _clear_movies_table(db_session)

    create_user_in_db(db_session, "admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for(client, "admin", "admin123")

    response = client.get(
        "/movies/9999",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 404
    data = response.json()
    assert "detail" in data
    assert data["detail"] == "Movie not found"


def test_create_movie(client, db_session):
    _clear_movies_table(db_session)

    create_user_in_db(db_session, "admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for(client, "admin", "admin123")

    payload = {
        "movieId": 300,
        "title": "Created Movie",
        "genres": "Sci-Fi",
    }

    response = client.post(
        "/movies",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["movieId"] == 300
    assert data["title"] == "Created Movie"
    assert data["genres"] == "Sci-Fi"

    movie_in_db = db_session.query(Movie).filter(Movie.movieId == 300).first()
    assert movie_in_db is not None
    assert movie_in_db.title == "Created Movie"


def test_update_movie(client, db_session):
    _clear_movies_table(db_session)

    create_user_in_db(db_session, "admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for(client, "admin", "admin123")

    movie = Movie(movieId=400, title="Old Title", genres="Old Genre")
    db_session.add(movie)
    db_session.commit()

    updated = {
        "title": "New Title",
        "genres": "New Genre",
    }

    response = client.put(
        "/movies/400",
        json=updated,
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["title"] == "New Title"
    assert data["genres"] == "New Genre"

    movie_in_db = db_session.query(Movie).filter(Movie.movieId == 400).first()
    assert movie_in_db is not None
    assert movie_in_db.title == "New Title"
    assert movie_in_db.genres == "New Genre"


def test_delete_movie(client, db_session):
    _clear_movies_table(db_session)

    create_user_in_db(db_session, "admin", "admin123", ["ROLE_ADMIN"])
    token = get_token_for(client, "admin", "admin123")

    movie = Movie(movieId=500, title="To Be Deleted", genres="Drama")
    db_session.add(movie)
    db_session.commit()

    before = client.get(
        "/movies/500",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert before.status_code == 200

    response = client.delete(
        "/movies/500",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code in (200, 204)

    after = client.get(
        "/movies/500",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert after.status_code == 404
