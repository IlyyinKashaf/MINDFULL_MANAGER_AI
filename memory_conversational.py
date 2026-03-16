import json
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import deque
from dotenv import load_dotenv
load_dotenv()

# LlamaIndex imports
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.core.llms import ChatMessage, MessageRole

# LangSmith
from langsmith.run_helpers import traceable

class ConversationMemory:
    """Manage conversation memory with JSON storage"""

    def __init__(self,
                 storage_path: str,
                 session_id: Optional[str] = None,
                 max_history: int = 10):
        """
        Initialize conversation memory

        Args:
            storage_path: Path to JSON file for storing conversations
            session_id: Unique session ID (generates new if None)
            max_history: Maximum number of exchanges to keep in buffer
        """
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

        self.session_id = session_id or str(uuid.uuid4())
        self.max_history = max_history

        # Initialize chat store
        self.chat_store = SimpleChatStore()

        # Load existing conversations - FIX: Initialize as dict with 'sessions' key
        self.conversations = self._load_conversations()
        
        # Ensure the structure is correct
        if "sessions" not in self.conversations:
            self.conversations["sessions"] = {}
        
        # Ensure current session exists
        if self.session_id not in self.conversations["sessions"]:
            self.conversations["sessions"][self.session_id] = []

        # Initialize buffer for current session
        self.buffer = ChatMemoryBuffer.from_defaults(
            token_limit=2000,
            chat_store=self.chat_store,
            chat_store_key=self.session_id
        )
        
        # Load existing messages into buffer
        self._load_messages_to_buffer()

    def _load_conversations(self) -> Dict:
        """Load conversations from JSON file"""
        if self.storage_path.exists():
            try:
                with open(self.storage_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Ensure we return a dict with sessions key
                    if isinstance(data, dict):
                        if "sessions" not in data:
                            data["sessions"] = {}
                        return data
                    else:
                        return {"sessions": {}}
            except:
                return {"sessions": {}}
        return {"sessions": {}}

    def _load_messages_to_buffer(self):
        """Load existing messages into the buffer"""
        if self.session_id in self.conversations["sessions"]:
            for msg in self.conversations["sessions"][self.session_id]:
                try:
                    role = MessageRole.USER if msg["role"] == "user" else MessageRole.ASSISTANT
                    self.buffer.put(ChatMessage(role=role, content=msg["content"]))
                except:
                    pass

    def _save_conversations(self):
        """Save conversations to JSON file"""
        # Prepare data for saving
        data = {
            "sessions": self.conversations.get("sessions", {}),
            "last_updated": datetime.now().isoformat()
        }

        # Ensure directory exists
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to file
        with open(self.storage_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @traceable(name="add_message", run_type="memory")
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to conversation history"""
        
        # Validate role
        if role not in ["user", "assistant"]:
            role = "user"  # Default to user if invalid

        # Create message for buffer
        message_role = MessageRole.USER if role == "user" else MessageRole.ASSISTANT
        chat_message = ChatMessage(
            role=message_role,
            content=content
        )

        # Add to buffer
        self.buffer.put(chat_message)

        # Ensure session exists in conversations
        if self.session_id not in self.conversations["sessions"]:
            self.conversations["sessions"][self.session_id] = []

        # Add to persistent storage
        self.conversations["sessions"][self.session_id].append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        })

        # Limit history size
        if len(self.conversations["sessions"][self.session_id]) > self.max_history * 2:
            self.conversations["sessions"][self.session_id] = self.conversations["sessions"][self.session_id][-self.max_history * 2:]

        # Save to file
        self._save_conversations()
        
        return True

    @traceable(name="get_history", run_type="memory")
    def get_history(self, format: str = "llamaindex") -> List:
        """Get conversation history"""

        if format == "llamaindex":
            # Return as LlamaIndex chat messages
            return self.buffer.get()
        else:
            # Return as simple dict list
            return self.conversations["sessions"].get(self.session_id, [])

    def get_recent_messages(self, count: int = 5) -> List[Dict]:
        """Get recent messages as simple dicts"""
        history = self.get_history(format="simple")
        return history[-count:] if history else []

    def get_history_string(self) -> str:
        """Get history as formatted string"""
        history = self.get_history(format="simple")

        lines = []
        for msg in history[-self.max_history:]:  # Only last max_history messages
            prefix = "User: " if msg["role"] == "user" else "Assistant: "
            lines.append(f"{prefix}{msg['content']}")

        return "\n".join(lines)

    @traceable(name="clear_history", run_type="memory")
    def clear_history(self):
        """Clear conversation history for current session"""
        if self.session_id in self.conversations["sessions"]:
            del self.conversations["sessions"][self.session_id]

        # Reset buffer
        self.buffer = ChatMemoryBuffer.from_defaults(
            token_limit=2000,
            chat_store=SimpleChatStore(),
            chat_store_key=self.session_id
        )

        self._save_conversations()
        return True

    def list_sessions(self) -> List[str]:
        """List all available sessions"""
        return list(self.conversations["sessions"].keys())

    def switch_session(self, session_id: str):
        """Switch to different session"""
        if session_id in self.conversations["sessions"]:
            self.session_id = session_id

            # Reset buffer with new session
            self.buffer = ChatMemoryBuffer.from_defaults(
                token_limit=2000,
                chat_store=SimpleChatStore(),
                chat_store_key=self.session_id
            )

            # Load existing messages for this session
            self._load_messages_to_buffer()
            return True
        else:
            # Create new session if it doesn't exist
            self.session_id = session_id
            self.conversations["sessions"][session_id] = []
            self.buffer = ChatMemoryBuffer.from_defaults(
                token_limit=2000,
                chat_store=SimpleChatStore(),
                chat_store_key=self.session_id
            )
            self._save_conversations()
            return True

    def get_session_summary(self, session_id: Optional[str] = None) -> Dict:
        """Get summary of a session"""
        target_session = session_id or self.session_id
        
        if target_session in self.conversations["sessions"]:
            messages = self.conversations["sessions"][target_session]
            return {
                "session_id": target_session,
                "message_count": len(messages),
                "user_messages": len([m for m in messages if m["role"] == "user"]),
                "assistant_messages": len([m for m in messages if m["role"] == "assistant"]),
                "first_message": messages[0]["timestamp"] if messages else None,
                "last_message": messages[-1]["timestamp"] if messages else None
            }
        return {
            "session_id": target_session,
            "message_count": 0,
            "error": "Session not found"
        }


class ConversationSummarizer:
    """Summarize conversations"""

    def __init__(self, llm):
        self.llm = llm

    @traceable(name="summarize_conversation", run_type="chain")
    def summarize(self, conversation: List[Dict]) -> str:
        """Summarize a conversation"""

        if not conversation:
            return "No conversation to summarize"

        # Format conversation
        lines = []
        for msg in conversation:
            prefix = "User: " if msg["role"] == "user" else "Assistant: "
            lines.append(f"{prefix}{msg['content']}")

        conversation_text = "\n".join(lines)

        # Generate summary
        prompt = f"Summarize this conversation in 2-3 sentences:\n\n{conversation_text}\n\nSummary:"
        
        try:
            summary = self.llm.complete(prompt)
            return summary.text
        except:
            return "Could not generate summary"

    def summarize_all(self, conversations: Dict) -> Dict:
        """Summarize all conversations"""
        summaries = {}

        sessions = conversations.get("sessions", {})
        for session_id, history in sessions.items():
            if len(history) >= 2:  # Only summarize if there's enough content
                summaries[session_id] = self.summarize(history)

        return summaries


def main():
    """Test conversation memory"""
    print("="*60)
    print("🧠 Testing Conversation Memory")
    print("="*60)

    # Initialize memory
    memory = ConversationMemory(
        storage_path="conversations.json",
        session_id="test_session_1",
        max_history=5
    )

    # Add some messages
    print("\n📝 Adding test messages...")
    memory.add_message("user", "What is workplace culture?")
    memory.add_message("assistant", "Workplace culture refers to the shared values and behaviors in an organization.")
    memory.add_message("user", "How does it affect productivity?")
    memory.add_message("assistant", "Good workplace culture increases productivity by improving employee satisfaction and engagement.")

    # Get history
    print("\n📜 Conversation History:")
    print("-"*50)
    history = memory.get_history(format="simple")
    for msg in history:
        print(f"{msg['role'].upper()}: {msg['content']}")

    print(f"\n📊 Session Info:")
    print(f"  Session ID: {memory.session_id}")
    print(f"  Total messages: {len(history)}")
    print(f"  Storage path: {memory.storage_path.absolute()}")

    # List all sessions
    print(f"\n📌 Available sessions: {memory.list_sessions()}")

    # Test session summary
    summary = memory.get_session_summary()
    print(f"\n📋 Session Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    print("\n✅ Test complete!")


if __name__ == "__main__":
    main()