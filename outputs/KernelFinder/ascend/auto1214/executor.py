"""Execute a layer chosen entirely by the order and blocks from the solver."""
from .layer import BARRIERS, BY_NODES, DEPS, NAMES, OUTPUTS, candidates
from .runtime import Capture, LOOKUP


class Plan:
    def __init__(self, solution, evaluate):
        self.evaluate = evaluate
        self.namespace = object()  # Never borrow an older plan's capture, even with identical nodes.
        choices = candidates()
        ids = solution["ids"]
        if not all(type(i) is int and 0 <= i < len(choices) for i in ids):
            raise ValueError("invalid variant ids")
        if [choices[i] for i in ids] != solution["selected"]:
            raise ValueError("inconsistent variant descriptions")
        pending = iter(ids)
        self.actions = []
        self.graphs_per_layer = 0
        seen = set()
        for nodes in solution['steps']:
            if not nodes or not all(type(i) is int and 0 <= i < len(NAMES) for i in nodes):
                raise ValueError("invalid block")
            if nodes[0] in BARRIERS:
                if len(nodes) != 1:
                    raise ValueError("invalid opaque block")
                action = NAMES[nodes[0]]
            else:
                index = next(pending, None)
                if index is None:
                    raise ValueError("missing variant")
                spec = choices[index]
                if spec['nodes'] != nodes:
                    raise ValueError("wrong variant for block")
                action = spec
                self.graphs_per_layer += int(spec['capture'])
            if seen.intersection(nodes) or not all(j in seen or j in nodes for i in nodes for j in DEPS[i]):
                raise ValueError("unsatisfied dependencies")
            seen.update(nodes)
            self.actions.append((tuple(nodes), action))
        if next(pending, None) is not None or seen != set(range(len(NAMES))):
            raise ValueError("incomplete schedule")

    def run(self, cache, frozen, layer, state, mix, weights, project, lookup):
        env = {}
        bindings = None
        for nodes, action in self.actions:
            i = nodes[0]
            if action == "input":
                env[i] = (state,)
            elif action == "previous":
                env[i] = (mix,)
            elif action == "attention":
                env[i] = (project(env[DEPS[i][0]][0]),)
            elif action == "lookup":
                routes = env[DEPS[i][0]][0][0].tolist()
                if len(routes) != 6 or len(set(routes)) != 6:
                    raise ValueError("invalid ordered expert ids")
                ids = sorted(routes)
                slots = tuple(routes.index(e) for e in ids)
                bindings = tuple(routes)
                env[i] = (slots, lookup(ids))
            elif action["capture"]:
                route_key = bindings if LOOKUP in BY_NODES[nodes]["inputs"] else None
                key = ("auto", self.namespace, layer, nodes, route_key)
                if key not in cache:
                    if frozen:
                        raise RuntimeError("new graph in timed workload")
                    cache[key] = Capture(self.evaluate, action, env, weights)
                graph = cache[key]
                if graph.weights is not weights:
                    raise RuntimeError("weight identity changed")
                env.update(graph(env))
            else:
                env.update(self.evaluate(action, env, weights))
        pair, gains, gate, final = (env[i] for i in OUTPUTS)
        return (*pair, *gains, *gate, final[0], routes)
