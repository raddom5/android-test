import uuid
from sqlalchemy import Column, String, DateTime, Boolean, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from db import Base

def uuid_str():
    return str(uuid.uuid4())

class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True, default=uuid_str)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    memory = relationship("UserMemory", back_populates="user", uselist=False)
    summaries = relationship("ConversationSummary", back_populates="user")

class UserMemory(Base):
    __tablename__ = "user_memory"
    user_id = Column(String, ForeignKey("users.id"), primary_key=True)
    display_name = Column(String, nullable=True)
    tone = Column(String, default="gentle")  # gentle|direct|short
    pronouns = Column(String, nullable=True)
    what_helps = Column(Text, nullable=True)     # store JSON string later if you want
    avoid_topics = Column(Text, nullable=True)   # store JSON string later if you want
    personalization_enabled = Column(Boolean, default=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user = relationship("User", back_populates="memory")

class ConversationSummary(Base):
    __tablename__ = "conversation_summaries"
    id = Column(String, primary_key=True, default=uuid_str)
    user_id = Column(String, ForeignKey("users.id"), index=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    summary_text = Column(Text, nullable=False)

    user = relationship("User", back_populates="summaries")
