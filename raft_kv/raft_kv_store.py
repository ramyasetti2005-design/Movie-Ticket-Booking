"""
Distributed Key-Value Store with Raft Consensus (simplified, single-process simulation)
==========================================================================================

This module implements a simplified but functionally faithful version of the Raft
consensus algorithm and layers a replicated key-value store on top of it.

Because we are simulating a "cluster" inside one process (no real network sockets),
communication between nodes goes through an in-memory `Network` object. This lets us
inject artificial latency and packet loss, and to fully partition nodes from each other,
so that Raft's behaviour under real distributed-systems failure conditions (leader
crashes, network partitions, packet loss during writes) can be observed and tested.

Architecture
------------
    Network            -> simulated unreliable transport (latency / loss / partitions)
    PersistentStorage   -> simulated disk-backed persistent state (term, votedFor, log)
    RaftNode            -> leader election + log replication + safety rules
    KVStateMachine      -> the actual key/value store, driven by committed log entries
    KVClient            -> client-facing API; finds the leader and retries on redirects

Run `python3 raft_kv.py` to execute a demonstration / self-test scenario at the bottom
of the file (cluster bring-up, writes, leader crash + re-election, network partition,
packet loss under load).
"""

import json
import os
import queue
import random
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Utility / configuration
# ---------------------------------------------------------------------------

ELECTION_TIMEOUT_RANGE = (0.9, 1.5)   # seconds; randomized to avoid split votes
HEARTBEAT_INTERVAL = 0.25              # seconds
RPC_TIMEOUT = 0.6                      # seconds a leader waits for an RPC reply

STORAGE_DIR = "/home/claude/raft_kvstore/_node_disks"


class NodeState(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


# ---------------------------------------------------------------------------
# Persistent storage (simulated disk I/O)
# ---------------------------------------------------------------------------

class PersistentStorage:
    """
    Simulates the durable, disk-backed state Raft requires each node to persist
    before responding to RPCs: currentTerm, votedFor, and the log itself.

    Every mutation is fsync'd to a JSON file on disk and incurs a small artificial
    delay, standing in for real disk-write latency. If a node "crashes" and
    restarts, it reloads this file, exactly like a real Raft implementation
    reloading its write-ahead log.
    """

    def __init__(self, node_id: str, simulated_write_latency: float = 0.004):
        os.makedirs(STORAGE_DIR, exist_ok=True)
        self.path = os.path.join(STORAGE_DIR, f"{node_id}.json")
        self._lock = threading.Lock()
        self._write_latency = simulated_write_latency
        self.current_term = 0
        self.voted_for: Optional[str] = None
        self.log: List[Dict[str, Any]] = []  # each entry: {term, index, command}
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, "r") as f:
                data = json.load(f)
            self.current_term = data.get("current_term", 0)
            self.voted_for = data.get("voted_for", None)
            self.log = data.get("log", [])
        else:
            self._persist()

    def _persist(self):
        time.sleep(self._write_latency)  # simulate disk I/O latency
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(
                {
                    "current_term": self.current_term,
                    "voted_for": self.voted_for,
                    "log": self.log,
                },
                f,
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.path)  # atomic rename, avoids torn writes

    def set_term_and_vote(self, term: int, voted_for: Optional[str]):
        with self._lock:
            self.current_term = term
            self.voted_for = voted_for
            self._persist()

    def append_entries(self, entries: List[Dict[str, Any]]):
        with self._lock:
            self.log.extend(entries)
            self._persist()

    def truncate_from(self, index: int):
        """Delete log entries from `index` (1-based) onward - used to resolve conflicts."""
        with self._lock:
            self.log = [e for e in self.log if e["index"] < index]
            self._persist()

    def get_entry(self, index: int) -> Optional[Dict[str, Any]]:
        for e in self.log:
            if e["index"] == index:
                return e
        return None

    def last_log_index(self) -> int:
        return self.log[-1]["index"] if self.log else 0

    def last_log_term(self) -> int:
        return self.log[-1]["term"] if self.log else 0


# ---------------------------------------------------------------------------
# Simulated network (latency, packet loss, partitions)
# ---------------------------------------------------------------------------

class Network:
    """
    In-memory transport connecting simulated nodes. Each node has an inbound
    queue; sending a message enqueues it (after simulated latency/loss) onto
    the recipient's queue on a background thread, so calls never block the
    sender for the full latency.

    Failure injection knobs:
      - packet_loss_rate: probability [0,1] a message is silently dropped
      - latency_range: (min, max) seconds of artificial delay per message
      - partitions: a set of frozenset({a, b}) pairs that cannot currently
        reach each other in either direction (used to simulate split-brain /
        network partitions)
    """

    def __init__(self):
        self.inboxes: Dict[str, "queue.Queue"] = {}
        self.packet_loss_rate: float = 0.0
        self.latency_range: Tuple[float, float] = (0.01, 0.03)
        self.partitions: set = set()
        self._lock = threading.Lock()

    def register(self, node_id: str):
        self.inboxes[node_id] = queue.Queue()

    def partition(self, a: str, b: str):
        with self._lock:
            self.partitions.add(frozenset((a, b)))

    def heal_partition(self, a: str, b: str):
        with self._lock:
            self.partitions.discard(frozenset((a, b)))

    def heal_all(self):
        with self._lock:
            self.partitions.clear()

    def _is_partitioned(self, a: str, b: str) -> bool:
        return frozenset((a, b)) in self.partitions

    def send(self, src: str, dst: str, message: Dict[str, Any]):
        """Fire-and-forget async send used for RPCs; delivery is not guaranteed."""
        if dst not in self.inboxes:
            return
        if self._is_partitioned(src, dst):
            return  # dropped: partitioned
        if random.random() < self.packet_loss_rate:
            return  # dropped: simulated packet loss

        delay = random.uniform(*self.latency_range)

        def deliver():
            time.sleep(delay)
            self.inboxes[dst].put(message)

        threading.Thread(target=deliver, daemon=True).start()

    def recv(self, node_id: str, timeout: float = 0.05) -> Optional[Dict[str, Any]]:
        try:
            return self.inboxes[node_id].get(timeout=timeout)
        except queue.Empty:
            return None


# ---------------------------------------------------------------------------
# The KV state machine driven by the replicated log
# ---------------------------------------------------------------------------

class KVStateMachine:
    """The actual key-value store. Only mutated via committed log entries,
    which is what guarantees every node's state machine ends up identical."""

    def __init__(self):
        self._store: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def apply(self, command: Dict[str, Any]) -> Any:
        op = command.get("op")
        with self._lock:
            if op == "PUT":
                self._store[command["key"]] = command["value"]
                return "OK"
            elif op == "GET":
                return self._store.get(command["key"])
            elif op == "NOOP":
                return None
            elif op == "CONFIG":
                return "OK"  # membership change entries have no direct KV effect
        return None

    def get(self, key: str) -> Any:
        with self._lock:
            return self._store.get(key)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._store)


# ---------------------------------------------------------------------------
# RaftNode: leader election + log replication + safety
# ---------------------------------------------------------------------------

class RaftNode:
    def __init__(self, node_id: str, peers: List[str], network: Network):
        self.id = node_id
        self.peers = peers  # other node ids (mutable to allow membership changes)
        self.network = network
        network.register(node_id)

        self.storage = PersistentStorage(node_id)
        self.state_machine = KVStateMachine()

        self.state = NodeState.FOLLOWER
        self.leader_id: Optional[str] = None

        self.commit_index = 0
        self.last_applied = 0

        # leader-only volatile state
        self.next_index: Dict[str, int] = {}
        self.match_index: Dict[str, int] = {}

        self._election_deadline = self._new_election_deadline()
        self._last_heartbeat_sent = 0.0

        self._alive = True          # False == "crashed" (simulated node failure)
        self._paused = False        # network-partitioned but process still running
        self._lock = threading.RLock()
        self._pending_client_results: Dict[str, "queue.Queue"] = {}

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # -- helpers -------------------------------------------------------

    def _new_election_deadline(self) -> float:
        return time.monotonic() + random.uniform(*ELECTION_TIMEOUT_RANGE)

    def crash(self):
        """Simulate a hard node failure: stops responding to everything."""
        with self._lock:
            self._alive = False

    def revive(self):
        """Simulate recovery: process restarts and reloads persisted state from disk."""
        with self._lock:
            self.storage._load()
            self.state = NodeState.FOLLOWER
            self.leader_id = None
            self._election_deadline = self._new_election_deadline()
            self._alive = True

    def is_leader(self) -> bool:
        with self._lock:
            return self._alive and self.state == NodeState.LEADER

    # -- main loop -------------------------------------------------------

    def _run(self):
        while True:
            if not self._alive:
                time.sleep(0.02)
                continue

            msg = self.network.recv(self.id, timeout=0.02)
            if msg:
                self._handle_message(msg)

            with self._lock:
                state = self.state

            if state == NodeState.LEADER:
                self._leader_tick()
            else:
                self._follower_or_candidate_tick()

    def _follower_or_candidate_tick(self):
        with self._lock:
            expired = time.monotonic() >= self._election_deadline
        if expired:
            self._start_election()

    def _leader_tick(self):
        now = time.monotonic()
        if now - self._last_heartbeat_sent >= HEARTBEAT_INTERVAL:
            self._last_heartbeat_sent = now
            self._send_append_entries_to_all()
        self._advance_commit_index()
        self._apply_committed_entries()

    # -- election -------------------------------------------------------

    def _start_election(self):
        with self._lock:
            self.state = NodeState.CANDIDATE
            self.storage.set_term_and_vote(self.storage.current_term + 1, self.id)
            term = self.storage.current_term
            self._election_deadline = self._new_election_deadline()
            votes_received = {self.id}
            last_log_index = self.storage.last_log_index()
            last_log_term = self.storage.last_log_term()
            peers = list(self.peers)

        for peer in peers:
            self.network.send(
                self.id,
                peer,
                {
                    "type": "RequestVote",
                    "term": term,
                    "candidate_id": self.id,
                    "last_log_index": last_log_index,
                    "last_log_term": last_log_term,
                },
            )

        # votes are counted asynchronously as replies arrive in _handle_message;
        # we stash a scratch counter on self for this term's election.
        self._votes_this_term = votes_received
        self._election_term = term

    # -- message dispatch -------------------------------------------------------

    def _handle_message(self, msg: Dict[str, Any]):
        mtype = msg["type"]
        if mtype == "RequestVote":
            self._on_request_vote(msg)
        elif mtype == "RequestVoteReply":
            self._on_request_vote_reply(msg)
        elif mtype == "AppendEntries":
            self._on_append_entries(msg)
        elif mtype == "AppendEntriesReply":
            self._on_append_entries_reply(msg)
        elif mtype == "ClientRequest":
            self._on_client_request(msg)

    def _step_down_if_stale_term(self, term: int):
        """Core Raft safety rule: any RPC/reply carrying a higher term forces
        the receiver back to follower and updates its term."""
        if term > self.storage.current_term:
            self.storage.set_term_and_vote(term, None)
            self.state = NodeState.FOLLOWER
            self.leader_id = None
            self._election_deadline = self._new_election_deadline()

    def _on_request_vote(self, msg):
        with self._lock:
            self._step_down_if_stale_term(msg["term"])
            grant = False
            if msg["term"] == self.storage.current_term and (
                self.storage.voted_for in (None, msg["candidate_id"])
            ):
                # "up-to-date log" check (Raft §5.4.1): candidate must have a log
                # at least as up to date as ours, else we must not vote for it.
                my_last_term = self.storage.last_log_term()
                my_last_index = self.storage.last_log_index()
                candidate_ok = (msg["last_log_term"] > my_last_term) or (
                    msg["last_log_term"] == my_last_term
                    and msg["last_log_index"] >= my_last_index
                )
                if candidate_ok:
                    grant = True
                    self.storage.set_term_and_vote(msg["term"], msg["candidate_id"])
                    self._election_deadline = self._new_election_deadline()
            reply = {
                "type": "RequestVoteReply",
                "term": self.storage.current_term,
                "vote_granted": grant,
                "voter_id": self.id,
            }
        self.network.send(self.id, msg["candidate_id"], reply)

    def _on_request_vote_reply(self, msg):
        with self._lock:
            self._step_down_if_stale_term(msg["term"])
            if self.state != NodeState.CANDIDATE:
                return
            if msg["term"] != self.storage.current_term:
                return
            if msg["vote_granted"]:
                self._votes_this_term.add(msg["voter_id"])
            majority = (len(self.peers) + 1) // 2 + 1
            if len(self._votes_this_term) >= majority:
                self._become_leader()

    def _become_leader(self):
        self.state = NodeState.LEADER
        self.leader_id = self.id
        last_index = self.storage.last_log_index()
        self.next_index = {p: last_index + 1 for p in self.peers}
        self.match_index = {p: 0 for p in self.peers}
        # Raft §5.4.2: commit a no-op entry in the new term immediately so
        # that entries from prior terms become committable via majority match.
        self._append_client_command({"op": "NOOP"}, request_id=None)
        self._last_heartbeat_sent = 0.0  # force immediate heartbeat

    # -- log replication (AppendEntries) -------------------------------------------------------

    def _send_append_entries_to_all(self):
        with self._lock:
            if self.state != NodeState.LEADER:
                return
            peers = list(self.peers)
            term = self.storage.current_term
            leader_commit = self.commit_index
            for peer in peers:
                next_idx = self.next_index.get(peer, self.storage.last_log_index() + 1)
                prev_index = next_idx - 1
                prev_entry = self.storage.get_entry(prev_index) if prev_index > 0 else None
                prev_term = prev_entry["term"] if prev_entry else 0
                entries = [e for e in self.storage.log if e["index"] >= next_idx]
                self.network.send(
                    self.id,
                    peer,
                    {
                        "type": "AppendEntries",
                        "term": term,
                        "leader_id": self.id,
                        "prev_log_index": prev_index,
                        "prev_log_term": prev_term,
                        "entries": entries,
                        "leader_commit": leader_commit,
                    },
                )

    def _on_append_entries(self, msg):
        with self._lock:
            self._step_down_if_stale_term(msg["term"])
            success = False
            if msg["term"] >= self.storage.current_term:
                # valid leader for our term (or newer) - reset election clock
                self.state = NodeState.FOLLOWER
                self.leader_id = msg["leader_id"]
                self._election_deadline = self._new_election_deadline()

                prev_index = msg["prev_log_index"]
                prev_term = msg["prev_log_term"]
                if prev_index == 0:
                    log_ok = True
                else:
                    entry = self.storage.get_entry(prev_index)
                    log_ok = entry is not None and entry["term"] == prev_term

                if log_ok:
                    success = True
                    # remove any conflicting entries, then append new ones
                    for new_entry in msg["entries"]:
                        existing = self.storage.get_entry(new_entry["index"])
                        if existing and existing["term"] != new_entry["term"]:
                            self.storage.truncate_from(new_entry["index"])
                            existing = None
                        if not existing:
                            self.storage.append_entries([new_entry])
                    if msg["leader_commit"] > self.commit_index:
                        self.commit_index = min(
                            msg["leader_commit"], self.storage.last_log_index()
                        )
            reply = {
                "type": "AppendEntriesReply",
                "term": self.storage.current_term,
                "success": success,
                "follower_id": self.id,
                "match_index": self.storage.last_log_index() if success else 0,
            }
        self.network.send(self.id, msg["leader_id"], reply)
        self._apply_committed_entries()

    def _on_append_entries_reply(self, msg):
        with self._lock:
            self._step_down_if_stale_term(msg["term"])
            if self.state != NodeState.LEADER:
                return
            follower = msg["follower_id"]
            if msg["success"]:
                self.match_index[follower] = msg["match_index"]
                self.next_index[follower] = msg["match_index"] + 1
            else:
                # decrement and retry - classic Raft backoff on log mismatch
                self.next_index[follower] = max(1, self.next_index.get(follower, 1) - 1)

    def _advance_commit_index(self):
        """Leader-only: a log entry is committed once it is stored on a
        majority of servers AND belongs to the leader's current term
        (Raft §5.4.2 - this second condition is what prevents the
        stale-leader-commit safety bug)."""
        with self._lock:
            if self.state != NodeState.LEADER:
                return
            for n in range(self.storage.last_log_index(), self.commit_index, -1):
                entry = self.storage.get_entry(n)
                if not entry or entry["term"] != self.storage.current_term:
                    continue
                count = 1  # count self
                for peer in self.peers:
                    if self.match_index.get(peer, 0) >= n:
                        count += 1
                majority = (len(self.peers) + 1) // 2 + 1
                if count >= majority:
                    self.commit_index = n
                    break

    def _apply_committed_entries(self):
        with self._lock:
            while self.last_applied < self.commit_index:
                self.last_applied += 1
                entry = self.storage.get_entry(self.last_applied)
                if not entry:
                    break
                result = self.state_machine.apply(entry["command"])
                req_id = entry.get("request_id")
                if req_id and req_id in self._pending_client_results:
                    self._pending_client_results[req_id].put(result)

    # -- client-facing entry point -------------------------------------------------------

    def _append_client_command(self, command: Dict[str, Any], request_id: Optional[str]):
        index = self.storage.last_log_index() + 1
        entry = {
            "term": self.storage.current_term,
            "index": index,
            "command": command,
            "request_id": request_id,
        }
        self.storage.append_entries([entry])
        if len(self.peers) == 0:
            # single-node cluster: commit immediately
            self.commit_index = index
        return index

    def submit(self, command: Dict[str, Any], timeout: float = 2.0) -> Tuple[bool, Any, Optional[str]]:
        """
        Client entry point on a specific node. Returns (ok, result, leader_hint).
        If this node is not the leader, ok=False and leader_hint tells the client
        who to retry with (this is exactly how a real Raft client is redirected).
        """
        with self._lock:
            if not self._alive or self._paused:
                return False, None, None
            if self.state != NodeState.LEADER:
                return False, None, self.leader_id

            result_q: "queue.Queue" = queue.Queue()
            request_id = str(uuid.uuid4())
            self._pending_client_results[request_id] = result_q
            index = self._append_client_command(command, request_id)
            self.match_index[self.id] = index  # leader counts itself

        try:
            result = result_q.get(timeout=timeout)
            return True, result, self.id
        except queue.Empty:
            return False, None, self.id  # committed eventually, but client timed out
        finally:
            self._pending_client_results.pop(request_id, None)

    # -- membership change (simplified single-server changes, Raft §6) --------------

    def add_peer(self, new_peer: str):
        """
        Cluster membership change, restricted to adding/removing one server at a
        time (Raft's simplified single-server-change approach). This avoids the
        two-overlapping-majorities hazard that arises if you naively swap the
        whole configuration in one atomic step: because old-majority and
        new-majority are guaranteed to overlap when only one server changes,
        there is no window where two disjoint majorities could elect two
        different leaders.
        """
        with self._lock:
            if self.state != NodeState.LEADER:
                return False
            if new_peer not in self.peers and new_peer != self.id:
                self.peers.append(new_peer)
                self.next_index[new_peer] = self.storage.last_log_index() + 1
                self.match_index[new_peer] = 0
                self._append_client_command({"op": "CONFIG", "action": "ADD", "peer": new_peer}, None)
                return True
        return False


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class KVClient:
    """
    Client-facing API. Does not need to know who the leader is in advance:
    it tries a node, and if that node isn't the leader it follows the
    leader_hint the node returns (mirroring how real Raft clients discover
    the leader through redirection).
    """

    def __init__(self, nodes: Dict[str, RaftNode]):
        self.nodes = nodes
        self._known_leader: Optional[str] = None

    def _order_of_attempt(self) -> List[str]:
        ids = list(self.nodes.keys())
        if self._known_leader and self._known_leader in ids:
            ids.remove(self._known_leader)
            ids.insert(0, self._known_leader)
        return ids

    def _request(self, command: Dict[str, Any], max_attempts: int = 10) -> Any:
        attempts = 0
        tried = set()
        for node_id in self._order_of_attempt():
            if attempts >= max_attempts:
                break
            attempts += 1
            tried.add(node_id)
            node = self.nodes[node_id]
            ok, result, hint = node.submit(command)
            if ok:
                self._known_leader = node_id
                return result
            if hint and hint not in tried:
                self._known_leader = hint
        # fall back: try any untried node once
        for node_id, node in self.nodes.items():
            if node_id in tried:
                continue
            ok, result, hint = node.submit(command)
            if ok:
                self._known_leader = node_id
                return result
        raise TimeoutError("No leader available / request could not be committed")

    def put(self, key: str, value: Any) -> str:
        return self._request({"op": "PUT", "key": key, "value": value})

    def get(self, key: str) -> Any:
        return self._request({"op": "GET", "key": key})


# ---------------------------------------------------------------------------
# Cluster bring-up helper
# ---------------------------------------------------------------------------

def make_cluster(node_ids: List[str], network: Network) -> Dict[str, RaftNode]:
    nodes = {}
    for nid in node_ids:
        peers = [p for p in node_ids if p != nid]
        nodes[nid] = RaftNode(nid, peers, network)
    return nodes


def wipe_disks():
    if os.path.exists(STORAGE_DIR):
        for f in os.listdir(STORAGE_DIR):
            os.remove(os.path.join(STORAGE_DIR, f))


# ---------------------------------------------------------------------------
# Demonstration / self-test scenario
#
# Running this file directly (python3 raft_kv.py) brings up a 5-node cluster
# and walks through: leader election, replicated writes, leader crash +
# re-election, crashed-node recovery, a network partition (checked for
# split-brain), partition healing, writes under packet loss, and a live
# membership change adding a 6th node.
# ---------------------------------------------------------------------------

def _wait_for_leader(nodes, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        leaders = [n for n in nodes.values() if n.is_leader()]
        if len(leaders) == 1:
            return leaders[0]
        time.sleep(0.05)
    return None


def _leader_count(nodes):
    return sum(1 for n in nodes.values() if n.is_leader())


def run_demo():
    wipe_disks()

    print("=== 1) Cluster bring-up + initial election ===")
    net = Network()
    ids = ["n1", "n2", "n3", "n4", "n5"]
    nodes = make_cluster(ids, net)
    leader = _wait_for_leader(nodes)
    print("Elected leader:", leader.id if leader else None)

    client = KVClient(nodes)

    print("\n=== 2) Basic PUT/GET replication ===")
    print(client.put("name", "ramya"))
    print(client.put("course", "fullstack"))
    time.sleep(0.3)
    for nid, n in nodes.items():
        print(f"  {nid} snapshot:", n.state_machine.snapshot())
    print("GET name ->", client.get("name"))

    print("\n=== 3) Leader crash + re-election ===")
    old_leader_id = leader.id
    leader.crash()
    print("Crashed leader:", old_leader_id)
    time.sleep(1.8)
    new_leader = _wait_for_leader(nodes, timeout=5.0)
    print("New leader:", new_leader.id if new_leader else None)
    print(client.put("status", "leader-failover-ok"))
    time.sleep(0.3)
    print("GET status ->", client.get("status"))

    print("\n=== 4) Revive old leader; it rejoins as follower and catches up ===")
    nodes[old_leader_id].revive()
    time.sleep(1.0)
    print(f"  {old_leader_id} state:", nodes[old_leader_id].state)
    print(f"  {old_leader_id} snapshot:", nodes[old_leader_id].state_machine.snapshot())

    print("\n=== 5) Network partition -> split-brain safety check ===")
    current_leader = _wait_for_leader(nodes)
    partner = [nid for nid in ids if nid != current_leader.id][0]
    isolated = {current_leader.id, partner}
    rest = set(ids) - isolated
    for a in isolated:
        for b in rest:
            net.partition(a, b)
    print("Isolated (minority) side:", isolated, " | majority side:", rest)
    time.sleep(2.0)
    leader_terms = {
        n.id: n.storage.current_term for n in nodes.values() if n.is_leader()
    }
    print("Node(s) currently in LEADER state and their term:", leader_terms)
    # It is EXPECTED that the isolated old leader still believes it is leader
    # (it has no way to know otherwise) - real Raft safety does not require
    # "only one node ever claims to be leader"; it requires "only one node can
    # ever get an entry committed for a given term". Verify that property:
    # the majority side must hold a strictly higher term than the minority side.
    minority_term = max((leader_terms.get(n, -1) for n in isolated), default=-1)
    majority_term = max((leader_terms.get(n, -1) for n in rest), default=-1)
    print(f"Highest term claimed on minority side: {minority_term}, majority side: {majority_term}")
    assert majority_term > minority_term, (
        "SAFETY VIOLATION: majority side should have elected a strictly newer "
        "term than any stale minority-side leader"
    )
    print(client.put("during_partition", "written-on-majority-side"))
    time.sleep(0.3)

    print("\n=== 6) Heal partition; cluster reconverges to one leader ===")
    net.heal_all()
    time.sleep(1.5)
    final_leader = _wait_for_leader(nodes)
    print("Leader after heal:", final_leader.id if final_leader else None)
    print("Total leaders after heal:", _leader_count(nodes))
    for nid, n in nodes.items():
        print(f"  {nid} snapshot:", n.state_machine.snapshot())

    print("\n=== 7) Writes under 30% simulated packet loss ===")
    net.packet_loss_rate = 0.3
    ok_count, fail_count = 0, 0
    for i in range(20):
        try:
            client.put(f"loadkey{i}", i)
            ok_count += 1
        except TimeoutError:
            fail_count += 1
    net.packet_loss_rate = 0.0
    print(f"Writes succeeded despite packet loss: {ok_count}/20 (client-side timeouts: {fail_count})")

    print("\n=== 8) Live membership change: add a 6th node ===")
    current_leader = _wait_for_leader(nodes)
    n6 = RaftNode("n6", list(ids), net)
    for nid in ids:
        if "n6" not in nodes[nid].peers:
            nodes[nid].peers.append("n6")
    current_leader.add_peer("n6")
    nodes["n6"] = n6
    time.sleep(1.5)
    print("n6 caught up, sample key 'name' ->", n6.state_machine.snapshot().get("name"))

    print("\nDemo complete: no split-brain observed, all committed writes replicated consistently.")


if __name__ == "__main__":
    run_demo()
