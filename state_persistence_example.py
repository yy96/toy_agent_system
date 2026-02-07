"""
Production State Persistence Patterns

This file demonstrates when and how to persist agent state in production systems.
These are examples - not integrated into main.py to keep it educational.

NOTE: The 'state' parameter in these examples refers to ExecState from main.py.
ExecState is a dataclass that needs to be converted to dict for JSON serialization.
"""

import json
import os
import time
from typing import Optional, Any
from dataclasses import asdict, dataclass
from datetime import datetime


# Example: Using a simple file-based store (in production, use Redis, DB, etc.)
class StateStore:
    """
    Example state persistence layer.

    In production, this would use Redis, PostgreSQL, MongoDB, etc.
    The 'state' parameter should be an ExecState instance (from main.py)
    or a dictionary representation of it.
    """

    def __init__(self, storage_path: str = "./agent_states"):
        self.storage_path = storage_path
        os.makedirs(storage_path, exist_ok=True)

    def save(self, session_id: str, state: Any) -> None:
        """
        Save state to persistent storage.

        Args:
            session_id: Unique identifier for this session/task
            state: ExecState instance (dataclass) - will be converted to dict
        """
        # Convert ExecState dataclass to dict if needed
        if hasattr(state, "__dict__") and not isinstance(state, dict):
            state_dict = asdict(state)  # Converts ExecState to dict
        else:
            state_dict = state  # Already a dict

        filepath = f"{self.storage_path}/{session_id}.json"
        with open(filepath, "w") as f:
            json.dump(
                {
                    "state": state_dict,  # This is the ExecState converted to dict
                    "timestamp": datetime.now().isoformat(),
                },
                f,
                indent=2,
            )

    def load(self, session_id: str) -> Optional[dict]:
        """
        Load state from persistent storage.

        Returns:
            Dictionary representation of ExecState (can be reconstructed into ExecState)
        """
        filepath = f"{self.storage_path}/{session_id}.json"
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
                return data["state"]  # Returns dict, can be used to recreate ExecState
        except FileNotFoundError:
            return None


# ============================================================================
# WHEN TO PERSIST STATE - Production Scenarios
# ============================================================================


def scenario_1_checkpoint_after_each_step(state, store, session_id):
    """
    SCENARIO 1: Checkpoint After Each Step
    - When: After every step execution
    - Why: Enable resume from any point if system crashes
    - Use case: Long-running tasks, critical operations

    Args:
        state: ExecState instance (from main.py)
        store: StateStore instance
        session_id: Unique session identifier
    """
    # After each step in execute_plan():
    # 'state' is an ExecState dataclass instance
    # StateStore.save() will convert it to dict using asdict()
    store.save(session_id, state)  # Pass ExecState directly
    # If crash happens, can resume from last checkpoint


def scenario_2_before_expensive_operations(state, store, session_id):
    """
    SCENARIO 2: Before Expensive Operations
    - When: Before LLM calls, external API calls, long computations
    - Why: Don't lose progress if expensive operation fails
    - Use case: Costly API calls, time-consuming operations

    Args:
        state: ExecState instance (from main.py)
    """
    # Before chat_text() calls:
    # 'state' is ExecState - will be serialized to dict
    store.save(session_id, state)
    # If LLM call fails, can retry without redoing previous steps


def scenario_3_multi_turn_conversations(state, store, session_id):
    """
    SCENARIO 3: Multi-Turn Conversations
    - When: After each user interaction completes
    - Why: Maintain conversation context across sessions
    - Use case: Chatbots, assistants with memory

    Args:
        state: ExecState instance (from main.py)
    """
    # After run_agent() completes:
    # 'state' is ExecState - StateStore.save() handles conversion
    store.save(session_id, state)
    # Next user message can load previous context


def scenario_4_async_task_queues(state, store, task_id):
    """
    SCENARIO 4: Async Task Queues
    - When: When task is queued, before execution, after completion
    - Why: Workers can pick up tasks, resume interrupted tasks
    - Use case: Background processing, distributed systems

    Args:
        state: ExecState instance (from main.py)
    """
    # When task is queued:
    # Store task metadata along with state
    task_data = {
        "status": "queued",
        "state": asdict(state),  # ExecState -> dict for nested storage
    }
    store.save(task_id, task_data)
    # Worker picks up task, loads state, executes, saves progress


def scenario_5_error_recovery(state, store, session_id):
    """
    SCENARIO 5: Error Recovery
    - When: Before risky operations, after successful recovery
    - Why: Rollback to last known good state
    - Use case: Operations that might fail (external APIs, file ops)
    """
    # Before risky operation:
    checkpoint = asdict(state)
    store.save(session_id, checkpoint)
    # If operation fails, can rollback to checkpoint


def scenario_6_audit_and_compliance(state, store, session_id):
    """
    SCENARIO 6: Audit and Compliance
    - When: At key decision points, final state
    - Why: Regulatory requirements, debugging, analytics
    - Use case: Financial systems, healthcare, legal

    Args:
        state: ExecState instance (from main.py)
    """
    # After planning:
    # Store plan separately for audit
    if state.plan:
        store.save(f"{session_id}_plan", {"plan": asdict(state.plan)})
    # After execution:
    # Store full ExecState
    store.save(f"{session_id}_final", state)
    # Full audit trail of agent decisions


def scenario_7_state_sharing_across_instances(state, store, session_id):
    """
    SCENARIO 7: State Sharing Across Instances
    - When: Continuously during execution
    - Why: Multiple workers/instances can access same state
    - Use case: Load balancing, horizontal scaling

    Args:
        state: ExecState instance (from main.py)
    """
    # Continuously update shared state:
    # 'state' is ExecState - will be serialized for sharing
    store.save(session_id, state)
    # Other instances can read/write same state


# ============================================================================
# PRODUCTION PATTERNS
# ============================================================================


class ProductionAgentState:
    """
    Enhanced state with persistence metadata
    """

    def __init__(self, session_id: str, store: StateStore):
        self.session_id = session_id
        self.store = store
        self.checkpoint_count = 0
        self.last_checkpoint_time = None

    def checkpoint(self, state, reason: str = "periodic"):
        """Create a checkpoint with metadata"""
        self.checkpoint_count += 1
        self.last_checkpoint_time = time.time()

        checkpoint_data = {
            "state": asdict(state),
            "metadata": {
                "checkpoint_number": self.checkpoint_count,
                "reason": reason,
                "timestamp": datetime.now().isoformat(),
            },
        }

        self.store.save(
            f"{self.session_id}_ckpt_{self.checkpoint_count}", checkpoint_data
        )

    def resume_from_checkpoint(self, checkpoint_num: Optional[int] = None):
        """Resume from a specific checkpoint or latest"""
        if checkpoint_num is None:
            # Find latest checkpoint
            checkpoint_num = self.checkpoint_count

        return self.store.load(f"{self.session_id}_ckpt_{checkpoint_num}")


# ============================================================================
# RECOMMENDED PERSISTENCE STRATEGY
# ============================================================================

"""
PRODUCTION RECOMMENDATIONS:

1. **Checkpoint Frequency:**
   - After each step: For critical/long-running tasks
   - Before expensive ops: LLM calls, external APIs
   - Periodic: Every N seconds for long tasks

2. **Storage Backend:**
   - Redis: Fast, good for session state
   - Database: PostgreSQL/MongoDB for audit trails
   - S3/Blob: For large state objects
   - In-memory + periodic flush: For high-throughput

3. **State Serialization:**
   - JSON: Simple, human-readable (what we use here)
   - MessagePack: More compact
   - Protocol Buffers: Type-safe, efficient
   
   NOTE: ExecState (dataclass) must be converted to dict using asdict()
   before JSON serialization. The StateStore.save() method handles this.

4. **State Size Management:**
   - Only store essential data
   - Compress large observations
   - Archive old states

5. **Concurrency:**
   - Use optimistic locking (version numbers)
   - Handle concurrent updates gracefully
   - Consider state immutability

6. **Recovery Strategy:**
   - Resume from last checkpoint
   - Replay from beginning (idempotent operations)
   - Partial recovery (skip completed steps)

7. **Reconstructing ExecState from stored dict:**
   ```python
   # Load state dict from storage
   state_dict = store.load(session_id)
   
   # Reconstruct ExecState (simplified - in practice need to handle Plan, PlanStep)
   from main import ExecState, Plan, PlanStep
   exec_state = ExecState(
       user_message=state_dict["user_message"],
       plan=Plan(**state_dict["plan"]) if state_dict["plan"] else None,
       observations=state_dict["observations"],
       draft=state_dict["draft"],
       issues=state_dict["issues"],
       errors=state_dict["errors"]
   )
   ```
"""
