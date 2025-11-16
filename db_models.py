# db_models.py
from sqlalchemy import create_engine, Column, Integer, String, Float, Table, MetaData
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DB_PATH = 'sqlite:///tdrs.db'
engine = create_engine(DB_PATH, echo=False)
Session = sessionmaker(bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True)
    username = Column(String, unique=True)
    # Add more profile columns: budget, travel_style, preferences (comma separated)
    budget = Column(String, nullable=True)
    travel_style = Column(String, nullable=True)
    preferences = Column(String, nullable=True)

class Rating(Base):
    __tablename__ = 'ratings'
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer)
    city = Column(String)
    rating = Column(Float)

def init_db():
    Base.metadata.create_all(engine)

if __name__ == "__main__":
    init_db()
    print("DB initialized at tdrs.db")
