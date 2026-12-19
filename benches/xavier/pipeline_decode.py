"""Two-stage causal decode schedules and optimistic early verification checks.

Inputs are local measurements. No network or second GPU is assumed present.
The splitting model charges the output head to stage two, preserves causal
ordering and allows exact overlap between different microbatches only.
"""
import math


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def makespan(widths, front, back, transfer=None):
    """Milliseconds for one request, starting and draining an empty pipeline."""
    a = link = b = 0.
    for n in widths:
        x, y, z = front[n], back[n], transfer[n] if transfer is not None else 0.
        require(0 < x < math.inf and 0 < y < math.inf and 0 <= z < math.inf, "cost")
        a += x
        link = max(link, a) + z
        b = max(b, link) + y
    require(b > 0, "empty schedule")
    return b


def schedules(n, groups):
    """All ordered subdivisions, including uneven widths."""
    require(isinstance(n, int) and isinstance(groups, int) and 1 <= groups <= n, "invalid subdivision")
    if groups == 1:
        yield (n,)
        return
    for w in range(1, n-groups+2):
        for tail in schedules(n-w, groups-1):
            yield (w, *tail)


def best_split(n, stages):
    """Find the best nontrivial subdivision at every cut, with a proof for pruned sizes.

    For a schedule of g waves, the slower device takes at least
    g * min(front[n]+back[n]) / 2, even with perfect overlap.
    """
    result = []
    for cut, (front, back) in stages.items():
        require(set(front) == set(back) == set(range(1,n+1)), "incomplete widths")
        for k in front:
            require(0 < front[k] < math.inf and 0 < back[k] < math.inf, "stage times")
        smallest = min(front[k]+back[k] for k in front)
        best, layout, tested = math.inf, (), 0
        for g in range(2,n+1):
            if g*smallest/2 >= best:
                break
            for order in schedules(n, g):
                span = makespan(order, front, back)
                if span < best:
                    best, layout = span, order
                tested += 1
        require(layout, "missing split")
        result.append(dict(cut=cut, baseline_ms=front[n]+back[n], best_ms=best,
                           waves=layout, tested=tested, ruled_out=(1<<(n-1))-1-tested))
    return result


def throughput(front, back, tokens, requests, link=0., reply=0.):
    """Steady-state ceilings for requests that can each have one step outstanding."""
    require(0 < front < math.inf and 0 < back < math.inf and tokens > 0 and
            isinstance(requests,int) and requests >= 1 and link >= 0 and reply >= 0, "service")
    interval = max(front, back, link, reply, (front+back+link+reply)/requests)
    return tokens*1000/interval


def copy_suffix(prefix, minimum=2, maximum=48, limit=32):
    """Longest repeated token suffix, most recent match first. Never sees the continuation."""
    require(0 < minimum <= maximum and limit > 0, "copy settings")
    t = len(prefix)
    longest, at = minimum-1, None
    # Search earlier ends. A match may overlap the current suffix. In that
    # case repeat the observed period, never read beyond the supplied prefix.
    for end in range(t-1, minimum-1, -1):
        if end <= longest or longest == maximum:
            break
        if prefix[end-1] != prefix[-1]:
            continue
        j = 1
        while j < maximum and j < end and prefix[end-1-j] == prefix[-1-j]:
            j += 1
        if j > longest:
            longest, at = j, end
    if at is None:
        return [], 0
    run = prefix[at:at+limit]
    return (run*((limit+len(run)-1)//len(run)))[:limit], longest


def extra_tokens(predicted, truth, first, budget=16):
    """How much extra target output one valid continuation could yield, including a bonus."""
    require(first > 0 and first <= len(truth) and budget > 0, "step")
    matched = 0
    for x,y in zip(predicted,truth):
        if x != y:
            break
        matched += 1
    # The first tile emits 'first' tokens after the anchor. To start another
    # tile before that result, the guessed prefix must include its bonus.
    if matched < first:
        return 0
    return min(len(truth)-first, budget, matched-first+1)


def paths(plan, width=16):
    require(len(plan)==2*width and plan[0][:3]==(-1,plan[0][1],0), "root")
    children = [{} for _ in plan]
    for j,(parent, token, depth, rank, score) in enumerate(plan):
        require(0 <= token < 202048 and 0 <= rank < width and 0 <= depth < width and
                math.isfinite(score) and score <= 0, "row")
        if j == 0:
            continue
        require(0 <= parent < j and depth == 1+plan[parent][2] and
                score <= plan[parent][4] and token not in children[parent], "noncausal or duplicate")
        children[parent][token] = j
    return children


def overflow(plan, anchor, truth, width=16):
    """Replay independent observed states. Output is an opportunity, not live decoding.

    The first wave has already exited its tree when the second sees work.
    At the handoff, the newly known token picks a subtree or cancels wave two.
    Conditional scores here are computed before looking at later truth.
    """
    require(truth and anchor==plan[0][1], "anchor")
    children = paths(plan,width)
    i = 0
    for j,token in enumerate(truth):
        child = children[i].get(token, -1)
        if child < 0 or j+1 == len(truth):
            return j+1, 0, 0., 0
        if child >= width:
            break
        i = child
    first = j+1
    # Include every descendant, even if it has low probability. A node
    # that is visited emits one token. These conditional probabilities use
    # proposal temperature, not calibrated probabilities of target hits.
    stack, expected, depth = [child], 0., 0
    while stack:
        i = stack.pop()
        expected += math.exp(plan[i][4]-plan[child][4])
        depth = max(depth, 1+plan[i][2]-plan[child][2])
        stack.extend(children[i].values())
    extra = 0
    i = child
    for token in truth[first:]:
        extra += 1
        i = children[i].get(token, -1)
        if i < 0:
            break
    return first, extra, expected, depth
