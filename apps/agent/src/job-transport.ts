/**
 * Where the agent's outbound frames go. The agent's job path calls one `send`; the transport
 * decides whether a frame crosses the cloud WebSocket or is handed to the local broker. Nothing
 * is installed by default: the agent entry point installs the cloud transport, or the local
 * broker in local mode, before any job runs.
 */
import type { JobEvent } from "../../../shared/agent-job";

/** A frame that is not a job event (heartbeat, hello, control). */
export type AgentControlFrame = { type: string; [k: string]: unknown };

export type AgentOutboundFrame = JobEvent | AgentControlFrame;

export interface AgentTransport {
  readonly kind: "cloud" | "local";
  /** Deliver one frame. Never throws. */
  send(msg: AgentOutboundFrame): void;
  /** True while frames sent now can reach their destination. */
  isLive(): boolean;
}

let transport: AgentTransport | undefined;

export function setAgentTransport(t: AgentTransport): void {
  transport = t;
}

/** The installed transport, or undefined before the agent entry point installs one. */
export function getAgentTransport(): AgentTransport | undefined {
  return transport;
}

/** Deliver one frame through the installed transport. A frame sent before any is installed is dropped. */
export function sendAgentFrame(msg: AgentOutboundFrame): void {
  transport?.send(msg);
}
