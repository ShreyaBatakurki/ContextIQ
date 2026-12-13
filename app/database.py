
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL, text

load_dotenv()

DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("POSTGRES_USER"),
    password=os.getenv("POSTGRES_PASSWORD"),
    host="localhost",
    port=5432,
    database=os.getenv("POSTGRES_DB"),
)

engine = create_engine(DATABASE_URL)



def test_connection():
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )

        extension = result.scalar()

        if extension == "vector":
            print("Database connected successfully!")
            print("pgvector extension is available!")
        else:
            print("Database connected, but pgvector is missing.")

