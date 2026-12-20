# Security Analysis and the SAR

A security analysis solves the grid as it is and after each contingency, and holds what flows against
what the branches may carry. `Model.security_analysis` does this for
[a model of any format](../getting_started/model.md#security-analysis). From CGMES (`--features cgmes`)
the contingencies can come from a dataset of the Contingency (CO) profile, and the result can be written
as one of the `SecurityAnalysisResult` (SAR) profile.

```python
import gridoxide

m = gridoxide.Model.load(profiles, buses="reported")
analysis = m.security_analysis(gridoxide.read_contingencies(co_files))
print(analysis.solved, analysis.stalled, analysis.violations[:1])
xml = analysis.to_sar(profiles, co_files, publisher=..., is_version_of=..., rights_holder=...,
                      generated_at=..., title=..., description=...)
```

```bash
gridox cgmes-security profiles/*.xml --contingencies co/*.xml --sar out.xml \
    --publisher <iri> --version-of <iri> --rights-holder <name> --generated-at <time>
```

## What it reports

`violations` has each limit exceeded at each end of a branch. Equipment a contingency takes out is not
monitored after it, as it carries nothing.

A SAR holds the violations, and the base case of each terminal a contingency violates.
`PowerFlowResult.value` is in percent, as the profile defines it. Two kinds of contingency have no
result, as the profile has no place for them:

- `stalled` lists those whose power flow did not converge;
- `absent` lists those of equipment the model does not have, which are not solved. A `BusbarSection` is
  such equipment, since the model has nodes and no busbars. So is what the TP leaves without a node,
  where the buses are the reported ones.

`worst_flows` keeps, for each end with a limit, its highest current after any one contingency and that
contingency, before curative actions: how close an end within its limits after every outage comes to
them. It is not in the SAR. A tie goes to the contingency of the lower id, so analyses of parts of the
contingencies, merged by `Worst::beats`, give what one analysis of them all does.

A TATL allows more than the PATL for a while, so one at or below its PATL is not a limit, and is left
out. Otherwise an end is held against every limit it has.

## Where the buses come from

With `buses="reported"` they are the TP's `TopologicalNode`s; otherwise they follow from the switches as
the SSH sets them. From the switches, one opened or closed in the model, as a remedial action does,
makes a different network. The TP was written for the switches as they were, and does not see it. On
ReliCapGrid's IGMs whose TP agrees with their switches (Belgovia, Britheim, Galia, Svedala) the two give
the same flows; Espheim's TP leaves equipment off that its switches connect. The command line takes the
TP's.

## Curative actions

In Rust, `Model::security_analysis` takes, by contingency, the remedial actions to apply after it: a
`Curative` has their mRIDs and the model with all of them applied. The contingency is solved, then
solved again in that model. The violations of that state carry the actions in `Violation::applied`, and
the SAR has a `RemedialActionApplied` for each action on each such result. Which actions go with a
contingency, and what they change, the caller decides from the RA data.

## Who takes the imbalance

What a state schedules seldom equals what it needs, and the difference has to land somewhere. That
choice can move the answer more than anything else here, and no CGMES attribute settles it:

| `sharing` | Who | Note |
|---|---|---|
| `capability` (default) | the generators in service that `participates`, by their `p_max` | from CGMES, `GeneratingUnit.maxOperatingP` |
| `reference` | what is at the angle reference | loads what is near it |
| `equal` | every bus where a generator holds a voltage, alike | ignores their size |

An `ExternalNetworkInjection` does not participate: it stands for a neighbouring grid, and files give it
a `maxP` so large that it would take all there is.

`GeneratingUnit.normalPF` would be the model's own statement, but in ReliCapGrid it is scaled per IGM, so
it cannot share across a merged model. Generator limits do not stop a share; `past_limits` lists
where one goes past them. None of these is a dispatch: reserves and control areas are not modelled.

## Limits

- Reactive limits are off by default (`enforce_q_limits`): a model whose voltage targets they cannot all
  hold does not converge with them, in the base case and so everywhere.
- What flows is monitored, in A or MVA, and voltages are not.
- A `contingentStatus` other than `outOfService` is an error.

See [the 2026 SV-IOP](./sv_iop_2026.md) for how this does on ReliCapGrid.
