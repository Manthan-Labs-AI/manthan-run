# Remote inference quick start

Use the models on your own Macs from another computer, a script, a coding tool or a teammate. This
needs a Manthan workspace. Local inference without an account is unchanged.

What you need: a Mac with Apple Silicon and macOS 14 or later that runs the model, a Manthan
workspace (signing up at [manthanlabs.io](https://manthanlabs.io) creates one), and any computer with `curl` or an OpenAI or Anthropic client.

## 1. Connect the Mac that will run the model

In the Manthan console, open **Run on your Mac** and choose **Create install code** (single use,
valid 15 minutes). The console shows a one-line command that installs Manthan Run and connects the
Mac. If Manthan Run is already installed, use the code directly:

```sh
manthan connect --code <install code>
manthan run qwen3.5-9b              # add --no-share to keep this Mac for yourself
```

`manthan run` prints who the Mac serves and the address to call it from another computer. Leave it
running: the Mac answers only while `manthan run` runs and the Mac is awake and online.

`manthan status --check` confirms the workspace accepts the saved key. The Mac appears on the
console's Run on your Mac page; workspace admins also see it in Fleet, with you as its owner. It opens
one outbound encrypted connection on port 443; no router or firewall change is needed.

## 2. Call it from anywhere

Create a workspace API key in the console (API keys). The base URL is `https://api.manthanlabs.io/v1`
(the API host is `api.manthanlabs.io`); `manthan run` prints the same address on the Mac ("From any
computer: ..."), and the console shows it under API keys and on Run on your Mac. Then on any other
computer:

```sh
export MANTHAN_API_KEY=<your key>
export MANTHAN_BASE_URL=https://api.manthanlabs.io/v1

curl "$MANTHAN_BASE_URL/models" \
  -H "Authorization: Bearer $MANTHAN_API_KEY"

curl "$MANTHAN_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $MANTHAN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-9b@byoc","messages":[{"role":"user","content":"Hello from another computer"}]}'
```

`@byoc` keeps the request on your workspace's own machines; without it, a model id your machines
serve still runs on them. If no Mac of yours serves the model at that moment, a `@byoc` request is
refused rather than sent anywhere else.

OpenAI-compatible clients use that base URL as it is. The Anthropic Messages API is at
`$MANTHAN_BASE_URL/messages`. The same key works for hosted models, coding plans
and your own machines; what it may do is set by your role in the workspace.

## 3. Coding tools on another Mac

```sh
manthan connect                 # once: install code or workspace key
manthan launch claude           # or: manthan launch opencode
```

Models labelled "your organization's machines" run on your connected Macs, with no inference fee.
See the [launcher guide](launch.md).

## 4. Several Macs, and your team

Connect as many Macs as you like, each with its own install code; requests go to one that serves the
requested model. One `manthan run` serves one model.

To share with a teammate, invite them from the console (Settings, Members) as a Member or an Org
admin; both may send requests. Invite them before they sign up: an email that already has its own
Manthan workspace cannot be added to another one. Each teammate takes a seat in your workspace. Teammates use their own
API keys. A connected Mac serves them unless it runs with `--no-share`. A shared Mac processes their
prompts; with `--debug` it saves only its owner's own requests.

Removing a member, revoking or rotating a key, or changing a role also applies to Macs that are
already connected.

## 5. What it costs

Requests that run on your workspace's own machines are not charged. Hosted models are charged per
use, and a pay-as-you-go model is used only when you choose it. Fair-use limits on the number of
queued and running requests apply to your own machines too.

## 6. Stop or disconnect

- Ctrl+C in the `manthan run` terminal stops serving.
- `manthan disconnect` removes the key from this Mac and switches it to local mode. The key itself
  keeps working until you revoke it under API keys in the console.
- Revoking the Mac's key in the console disconnects the Mac and stops requests reaching it.

## What passes through Manthan

Requests and answers travel through the Manthan API over HTTPS and the Mac's encrypted connection;
they are not end-to-end encrypted between your client and your Mac. Prompts are removed from
Manthan's job records when the request finishes and answers after 24 hours. Usage figures (tokens,
timing) are kept. In local mode (`manthan serve`) nothing contacts Manthan. See
[connected mode](connected-mode.md#what-leaves-the-mac).
