// Plain-word cards for each kind of brick: what it does, why it matters, what to look for.

export type Explainer = { what: string; why?: string; look: string }

export const EXPLAIN: Record<string, Explainer> = {
  Task: {
    what: 'The job you give the agent. It goes to the model as the first message, right after the instructions.',
    look: 'Every run starts from exactly these words. Ten runs of the same words can still go different ways.',
  },
  Conversation: {
    what: 'A person talking to the agent: several messages, one after another. Each message runs the agent from the start, and its models keep the conversation so far.',
    why: '“It remembers what I said” is Memory at work: every turn, the whole conversation so far is sent again. Keep only the last few messages and something said early is gone.',
    look: 'Watch each message arrive on the brick, and the pile the model is sent grow with every message.',
  },
  Model: {
    what: 'The language model. Each turn it reads everything it is sent (the instructions, the tool descriptions, the task and everything that has happened so far) and decides one thing: ask for a tool, or answer.',
    why: 'It remembers nothing between turns. The program sends it the whole story again, every turn. That is all it knows.',
    look: 'Watch it go round: think, ask for a tool, read the result, think again. That circle is the whole agent.',
  },
  Tool: {
    what: 'A function the model can ask for. The model never runs it. It writes a request, the program runs the tool and sends the result back as a new message.',
    why: 'The model only knows a tool by its name and its description. Change the description and you change when it gets used.',
    look: 'The dashed line coming back is the result going back to the model that asked for it. It reads it on its next turn, with everything else.',
  },
  Specialist: {
    what: 'A second model that your Model can ask, like a tool. Often called a sub-agent. Your Model writes it a request; it works on that with its own instructions and its own tools, then its answer goes back as the result.',
    why: "It starts fresh every time it's asked. It never sees your Model's task, instructions or history: only the request. Whatever the request leaves out, it doesn't know.",
    look: 'The dashed frame is its own conversation. Click one of its turns under the canvas to see exactly what it was sent: usually much less than your Model.',
  },
  Documents: {
    what: 'Text the agent can draw on. Each turn, the program searches it for the latest message and pastes the best few passages into what the model is sent.',
    why: 'The model never reads your documents. It sees only the passages the search picked. A wrong passage, or none, and it answers without the facts.',
    look: 'Click a turn: “From the documents” shows exactly which passages were pasted in.',
  },
  Memory: {
    what: "The list of messages that grows each turn: the task, the model's own earlier replies and every tool result. It doesn't think; it decides what the model is sent.",
    why: "All of it is sent to the model again on every turn. Keep only the last few messages and anything older is gone: the model can't know it any more.",
    look: 'Click a turn under the canvas to see exactly what was sent, piece by piece.',
  },
  Router: {
    what: 'Sends the run one way or another. Each way out has words to look for in the last message; anything else goes to “otherwise”.',
    why: 'A fixed rule is predictable. A model deciding is flexible but varies. Seeing which one you have helps you trust the run.',
    look: 'Each line in its settings becomes a way out at the bottom of the brick.',
  },
  Check: {
    what: 'Looks at an answer before it goes on: by a rule (words it must or mustn’t have, valid JSON, its length) or by a model answering your yes/no question.',
    why: 'Reliable agents mostly come from the program around the model, not a better model. Told what was wrong, a model can often fix its own answer.',
    look: 'A failed check sends the reason back. Watch the model read it and try again.',
  },
  HumanCheck: {
    what: 'Pauses the run and asks a person to approve before it goes on.',
    why: 'Some steps should not happen without a person saying yes, like sending a message or paying.',
    look: 'Approve carries on. Reject goes wherever you wire it, or ends the run.',
  },
  Stop: {
    what: 'Where the run ends: when the model answers instead of asking for a tool, or when it reaches the turn limit.',
    why: 'Without a limit, an agent that keeps asking for tools would keep going, and every turn costs time.',
    look: 'Green means the answer was right, red means it was not.',
  },
}
