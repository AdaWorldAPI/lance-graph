Written before the runs, 2026-12-27.
H1 Additions only: horizon 1 already equals every horizon (8 -> 45, stop). The state is the live set plus the closure
   among the nodes that are not live. Adding edges composes.
H2 More nodes (edges into the root left out): the horizon where nothing more is gained is n-1 for additions and
   withdrawals together (3 at 4 nodes, so 4 at 5 nodes, 5 at 6), and smaller for withdrawals alone.
H3 Non-recursive counts: the horizon stops at the number of relations that may change (chain r,s,t: at most 3).
H4 Withdrawals, horizon k: the state can be a SUBSET OF THE CAUSES (a mask over the edge lane), at most 2 incoming
   edges per node for k=1, 4 for k=2, however many edges there are.
H5 Existence of a joined answer: k+1 witnesses that share no row settle any k withdrawals. A count has no such shortcut.
H6 Keep against fold, triangle total. F = one fold, R = one read of the kept view, U = its upkeep when another relation changes.
   At 256 ids keeping never wins (R is not below F by enough). At 16384 ids it wins only if one relation gets far more
   than 10 times the changes of the other two.
H7 Reachability, one withdrawal: building the dominator index costs 2 to 10 recomputations, so it pays from about that
   many questions between two changes. The round test settles most withdrawals first.
