import json
from typing import Generator
from datetime import datetime, timedelta
#from users_db import USERS_DB
import bcrypt
import jwt
from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from sqlalchemy.orm import Session

from db import Base, engine, SessionLocal
from models import Movie, Link, Rating, Tag, User

SECRET_KEY = "super_secret_key"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

app = FastAPI()
security = HTTPBearer()

# create tables if they do not exist
Base.metadata.create_all(bind=engine)


# ------------ DB SESSION DEPENDENCY ------------

def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ------------ AUTH HELPERS ------------

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(
        plain_password.encode("utf-8"),
        hashed_password.encode("utf-8"),
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
) -> User:
    token = credentials.credentials
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")

    username = payload.get("sub")
    if not username:
        raise HTTPException(status_code=401, detail="Invalid token payload")

    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    return user


def get_admin_user(
    current_user: User = Depends(get_current_user),
) -> User:
    if "ROLE_ADMIN" not in current_user.roles.split(","):
        raise HTTPException(status_code=403, detail="Admin role required")
    return current_user


# ------------ SCHEMAS ------------

class LoginData(BaseModel):
    username: str
    password: str


class UserCreate(BaseModel):
    username: str
    password: str
    roles: list[str]


class UserOut(BaseModel):
    id: int
    username: str
    roles: list[str]

    class Config:
        orm_mode = True


# ------------ SERIALIZATION HELPERS ------------

def movie_to_dict(m: Movie) -> dict:
    return {
        "id": m.id,
        "movieId": m.movieId,
        "title": m.title,
        "genres": m.genres,
    }


def link_to_dict(l: Link) -> dict:
    return {
        "id": l.id,
        "movieId": l.movieId,
        "imdbId": l.imdbId,
        "tmdbId": l.tmdbId,
    }


def rating_to_dict(r: Rating) -> dict:
    return {
        "id": r.id,
        "userId": r.userId,
        "movieId": r.movieId,
        "rating": r.rating,
        "timestamp": r.timestamp,
    }


def tag_to_dict(t: Tag) -> dict:
    return {
        "id": t.id,
        "userId": t.userId,
        "movieId": t.movieId,
        "tag": t.tag,
        "timestamp": t.timestamp,
    }


# ------------ ROOT ------------

@app.get("/")
def read_root():
    return {"Hello": "World"}


# =================================================
#                    AUTH
# =================================================

@app.post("/login")
def login(data: LoginData, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == data.username).first()
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    if not verify_password(data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    now = datetime.utcnow()
    payload = {
        "sub": user.username,
        "user_id": user.id,
        "roles": user.roles.split(","),
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    }

    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return {"access_token": token, "token_type": "bearer"}


@app.post("/users", response_model=UserOut, status_code=201)
def create_user(
    user_in: UserCreate,
    db: Session = Depends(get_db),
    admin_user: User = Depends(get_admin_user),
):
    existing = db.query(User).filter(User.username == user_in.username).first()
    if existing:
        raise HTTPException(status_code=400, detail="Username already exists")

    user = User(
        username=user_in.username,
        password_hash=hash_password(user_in.password),
        roles=",".join(user_in.roles),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return UserOut(
        id=user.id,
        username=user.username,
        roles=user.roles.split(","),
    )


@app.get("/user_details", response_model=UserOut)
def user_details(current_user: User = Depends(get_current_user)):
    return UserOut(
        id=current_user.id,
        username=current_user.username,
        roles=current_user.roles.split(","),
    )


# =================================================
#                    MOVIES
# =================================================

@app.get("/movies")
def get_movies(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    movies = db.query(Movie).all()
    return [movie_to_dict(m) for m in movies]


@app.post("/movies", status_code=201)
def create_movie(
    movie: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    new_movie = Movie(
        movieId=movie["movieId"],
        title=movie["title"],
        genres=movie["genres"],
    )
    db.add(new_movie)
    db.commit()
    db.refresh(new_movie)
    return movie_to_dict(new_movie)


@app.get("/movies/{movie_id}")
def get_movie(
    movie_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    movie = db.query(Movie).filter(Movie.movieId == movie_id).first()
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")
    return movie_to_dict(movie)


@app.put("/movies/{movie_id}")
def update_movie(
    movie_id: int,
    movie_data: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    movie = db.query(Movie).filter(Movie.movieId == movie_id).first()
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")

    movie.title = movie_data.get("title", movie.title)
    movie.genres = movie_data.get("genres", movie.genres)

    db.commit()
    db.refresh(movie)
    return movie_to_dict(movie)


@app.delete("/movies/{movie_id}", status_code=204)
def delete_movie(
    movie_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    movie = db.query(Movie).filter(Movie.movieId == movie_id).first()
    if not movie:
        raise HTTPException(status_code=404, detail="Movie not found")

    db.delete(movie)
    db.commit()
    return


# =================================================
#                    LINKS
# =================================================

@app.get("/links")
def get_links(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    links = db.query(Link).all()
    return [link_to_dict(l) for l in links]


@app.post("/links", status_code=201)
def create_link(
    link: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    new_link = Link(
        movieId=link["movieId"],
        imdbId=link["imdbId"],
        tmdbId=link["tmdbId"],
    )
    db.add(new_link)
    db.commit()
    db.refresh(new_link)
    return link_to_dict(new_link)


@app.get("/links/{link_id}")
def get_link(
    link_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    link = db.query(Link).filter(Link.id == link_id).first()
    if not link:
        raise HTTPException(status_code=404, detail="Link not found")
    return link_to_dict(link)


@app.put("/links/{link_id}")
def update_link(
    link_id: int,
    link_data: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    link = db.query(Link).filter(Link.id == link_id).first()
    if not link:
        raise HTTPException(status_code=404, detail="Link not found")

    link.movieId = link_data.get("movieId", link.movieId)
    link.imdbId = link_data.get("imdbId", link.imdbId)
    link.tmdbId = link_data.get("tmdbId", link.tmdbId)

    db.commit()
    db.refresh(link)
    return link_to_dict(link)


@app.delete("/links/{link_id}", status_code=204)
def delete_link(
    link_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    link = db.query(Link).filter(Link.id == link_id).first()
    if not link:
        raise HTTPException(status_code=404, detail="Link not found")

    db.delete(link)
    db.commit()
    return


# =================================================
#                    RATINGS
# =================================================

@app.get("/ratings")
def get_ratings(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    ratings = db.query(Rating).all()
    return [rating_to_dict(r) for r in ratings]


@app.post("/ratings", status_code=201)
def create_rating(
    rating: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    new_rating = Rating(
        userId=rating["userId"],
        movieId=rating["movieId"],
        rating=rating["rating"],
        timestamp=rating["timestamp"],
    )
    db.add(new_rating)
    db.commit()
    db.refresh(new_rating)
    return rating_to_dict(new_rating)


@app.get("/ratings/{rating_id}")
def get_rating(
    rating_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rating = db.query(Rating).filter(Rating.id == rating_id).first()
    if not rating:
        raise HTTPException(status_code=404, detail="Rating not found")
    return rating_to_dict(rating)


@app.put("/ratings/{rating_id}")
def update_rating(
    rating_id: int,
    rating_data: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rating = db.query(Rating).filter(Rating.id == rating_id).first()
    if not rating:
        raise HTTPException(status_code=404, detail="Rating not found")

    rating.userId = rating_data.get("userId", rating.userId)
    rating.movieId = rating_data.get("movieId", rating.movieId)
    rating.rating = rating_data.get("rating", rating.rating)
    rating.timestamp = rating_data.get("timestamp", rating.timestamp)

    db.commit()
    db.refresh(rating)
    return rating_to_dict(rating)


@app.delete("/ratings/{rating_id}", status_code=204)
def delete_rating(
    rating_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rating = db.query(Rating).filter(Rating.id == rating_id).first()
    if not rating:
        raise HTTPException(status_code=404, detail="Rating not found")

    db.delete(rating)
    db.commit()
    return


# =================================================
#                      TAGS
# =================================================

@app.get("/tags")
def get_tags(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    tags = db.query(Tag).all()
    return [tag_to_dict(t) for t in tags]


@app.post("/tags", status_code=201)
def create_tag(
    tag: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    new_tag = Tag(
        userId=tag["userId"],
        movieId=tag["movieId"],
        tag=tag["tag"],
        timestamp=tag["timestamp"],
    )
    db.add(new_tag)
    db.commit()
    db.refresh(new_tag)
    return tag_to_dict(new_tag)


@app.get("/tags/{tag_id}")
def get_tag(
    tag_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    tag = db.query(Tag).filter(Tag.id == tag_id).first()
    if not tag:
        raise HTTPException(status_code=404, detail="Tag not found")
    return tag_to_dict(tag)


@app.put("/tags/{tag_id}")
def update_tag(
    tag_id: int,
    tag_data: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    tag = db.query(Tag).filter(Tag.id == tag_id).first()
    if not tag:
        raise HTTPException(status_code=404, detail="Tag not found")

    tag.userId = tag_data.get("userId", tag.userId)
    tag.movieId = tag_data.get("movieId", tag.movieId)
    tag.tag = tag_data.get("tag", tag.tag)
    tag.timestamp = tag_data.get("timestamp", tag.timestamp)

    db.commit()
    db.refresh(tag)
    return tag_to_dict(tag)


@app.delete("/tags/{tag_id}", status_code=204)
def delete_tag(
    tag_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    tag = db.query(Tag).filter(Tag.id == tag_id).first()
    if not tag:
        raise HTTPException(status_code=404, detail="Tag not found")

    db.delete(tag)
    db.commit()
    return
