"""The brick kinds an agent is built from: their settings and their ports.

The catalog is sent to the editor, which builds its palette, settings forms and
wiring rules from it. Ports are typed:
  flow    the run moves along it (Task → Model → Stop, a Router's ways out, …)
  tools   a Model asks a Tool (or a Specialist) for something; the answer always comes back to that Model
  memory  a Memory brick decides what of the history a Model is sent
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Param:
    name: str
    kind: str                       # text | longtext | int | float | bool | choice
    default: object
    label: str
    help: str = ""
    choices: list[str] | None = None
    min: float | None = None
    max: float | None = None
    show_if: dict | None = None     # only shown when another setting has one of these values: {"source": ["fixed answer"]}


@dataclass
class Port:
    id: str
    dir: str                        # in | out
    kind: str                       # flow | tools | memory
    side: str                       # top | bottom | left | right
    label: str = ""
    many: bool = False              # can more than one wire use it?


@dataclass
class Kind:
    type: str
    label: str
    color: str
    description: str
    params: list[Param]
    ports: list[Port]
    dynamic_ports: str | None = None    # "routes": one flow-out port per route, from the Router's settings
    singleton: bool = False


def P(name, kind, default, label, help="", **kw) -> Param:  # noqa: N802 - short constructor, like Brick's
    return Param(name, kind, default, label, help, **kw)


BUILTIN_TOOLS = ["search_shelf", "calculator", "get_weather", "clock", "send_message"]
PROVIDERS = ["lmstudio", "ollama", "openai", "anthropic"]

KINDS: dict[str, Kind] = {}


def register(k: Kind) -> None:
    KINDS[k.type] = k


register(Kind(
    "Task", "Task", "#94a3b8",
    "What you ask the agent to do. Every run starts here.",
    [P("task", "longtext", "", "The task", "The words the agent gets as its first message.")],
    [Port("next", "out", "flow", "bottom")], singleton=True))

def model_params(instructions_help: str) -> list[Param]:
    """What a model needs: where it runs, which one, its instructions and how it answers. Model and Specialist share them."""
    return [
        P("provider", "choice", "lmstudio", "Runs on", "Where the model runs. LM Studio and Ollama run on this computer.",
          choices=PROVIDERS),
        P("model", "text", "qwen/qwen3.5-4b", "Model", "The model's name in that app, for example qwen/qwen3.5-4b."),
        P("instructions", "longtext", "", "Instructions", instructions_help),
        P("thinking", "bool", False, "Thinks first",
          "Lets the model write to itself before it acts. Slower, and on small models it can even skip a tool it needed."),
        P("temperature", "float", 0.7, "Temperature",
          "How much it varies. 0 picks the most likely word every time; higher values vary more between runs.",
          min=0, max=2),
        P("context", "int", 8192, "Context limit",
          "How many tokens it can be sent at once. Anything beyond this has to be cut.", min=512, max=262144),
    ]


register(Kind(
    "Model", "Model", "#f4834a",
    "The language model. Each turn it reads everything it is sent and decides one thing: ask for a tool, or answer.",
    model_params("The standing instructions it reads before everything else, on every turn."),
    [Port("in", "in", "flow", "top", many=True),
     Port("memory", "in", "memory", "left"),
     Port("tools", "out", "tools", "right", "asks for a tool", many=True),
     Port("answer", "out", "flow", "bottom", "answer")]))

register(Kind(
    "Tool", "Tool", "#2fbfd0",
    "A function the model can ask for. The model never runs it: it writes a request, the program runs the tool and sends the result back.",
    [P("name", "text", "search", "Name", "The name the model uses to ask for it, like search_shelf."),
     P("description", "longtext", "", "Description",
       "The model only knows a tool from this. Change it and you change when the model uses it."),
     P("inputs", "longtext", "query: what to search for", "Inputs",
       "One per line: the name, a colon, then what it is."),
     P("source", "choice", "built-in", "What answers", "A built-in tool, or a fixed answer you write.",
       choices=["built-in", "fixed answer"]),
     P("builtin", "choice", "search_shelf", "Built-in tool", choices=BUILTIN_TOOLS,
       show_if={"source": ["built-in"]}),
     P("reply", "longtext", "", "Fixed answer", "What the tool says back, every time.",
       show_if={"source": ["fixed answer"]}),
     P("changes_things", "bool", False, "Changes things",
       "On for tools that do something in the world, like sending a message. They are faked in a dry run.")],
    [Port("in", "in", "tools", "left", many=True)]))

register(Kind(
    "Specialist", "Specialist", "#e6c14f",
    "Another model that a Model can ask, like a tool (often called a sub-agent). It starts fresh with only the request, "
    "works with its own tools, and its answer goes back to the model that asked.",
    [P("name", "text", "expert", "Name", "The name it's asked by, like weather_expert."),
     P("description", "longtext", "", "What it's good at",
       "The model that asks it only knows it from this, like any tool. Change it and you change when it gets asked."),
     *model_params("Its own standing instructions. It never sees the instructions of the model that asks it.")],
    [Port("asked", "in", "tools", "left", "asked like a tool", many=True),
     Port("tools", "out", "tools", "right", "asks for a tool", many=True)]))

register(Kind(
    "Memory", "Memory", "#ee6aa7",
    "What of the history the model is sent each turn. Everything it knows comes from here and the instructions.",
    [P("keep", "choice", "everything", "Keep",
       "Everything so far; only the most recent messages; or as much as fits in the model's limit, cutting the oldest first.",
       choices=["everything", "last messages", "what fits"]),
     P("last", "int", 6, "How many", "How many of the most recent messages to keep.", min=1, max=200,
       show_if={"keep": ["last messages"]})],
    [Port("out", "out", "memory", "right", "sent every turn", many=True)]))

register(Kind(
    "Router", "Router", "#8d9bb5",
    "Sends the run one way or another, by a rule you write.",
    [P("routes", "longtext", "refund: refund\nquestion: ?", "Ways out",
       "One per line: a name, a colon, then words to look for in the last message. Anything else goes to 'otherwise'.")],
    [Port("in", "in", "flow", "top", many=True), Port("otherwise", "out", "flow", "bottom", "otherwise")],
    dynamic_ports="routes"))

register(Kind(
    "HumanCheck", "Human check", "#dfe3ea",
    "Pauses the run and asks a person to approve before it goes on.",
    [P("show", "choice", "the answer", "Show the person", choices=["the answer", "the tool call"])],
    [Port("in", "in", "flow", "top", many=True), Port("approve", "out", "flow", "bottom", "approve"),
     Port("reject", "out", "flow", "right", "reject")]))

register(Kind(
    "Stop", "Stop", "#5d6578",
    "Where the run ends: when the model answers, or when it reaches the turn limit.",
    [P("max_turns", "int", 8, "Turn limit", "The run stops after this many model turns, finished or not.",
       min=1, max=100)],
    [Port("in", "in", "flow", "top", many=True)]))


def route_names(params: dict) -> list[str]:
    """A Router's ways out, from its settings, in order (without 'otherwise')."""
    names = []
    for line in str(params.get("routes", "")).splitlines():
        name = line.split(":", 1)[0].strip()
        if name and name not in names and name != "otherwise":
            names.append(name)
    return names


def ports_of(node: dict) -> list[Port]:
    k = KINDS.get(node.get("type", ""))
    if not k:
        return []
    ports = list(k.ports)
    if k.dynamic_ports == "routes":
        ports = ports[:1] + [Port(f"route:{n}", "out", "flow", "bottom", n) for n in route_names(node.get("params", {}))] \
            + ports[1:]
    return ports


def defaults(kind: str) -> dict:
    return {p.name: p.default for p in KINDS[kind].params}


def catalog() -> dict:
    return {"kinds": [asdict(k) for k in KINDS.values()]}
