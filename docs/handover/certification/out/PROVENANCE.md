# Provenance of every output (handover prompt 24 Part B). Written 2026-12-17T19:15:47Z.

## Trees (detached worktrees of the main checkout, removed at the end; each was clean throughout apart from the venv symlink and, in 'before' and 'r35', the copied tool file, restored before removal)
- before = 261f53eb055f7de9eb634d23b166d534bc975eaf (prompt 22's parent); worktree SecondaryGWKit-cert24-before
- after  = 3329c5da7a8a9357522208b588445d3d9aa7e7c6 (handover-remedial head, Part A's commit); worktree SecondaryGWKit-cert24-after
- r35    = 9ac989aeda4b5c8a828d21896ce409a8fc6a4c99 (R35's tree); worktree SecondaryGWKit-cert24-r35
- the tool that wrote every reading and made every comparison: tools/store_value_diff.py of the after tree, SHA-256 f3d8276b2f53888d2e9cd223b68070e38500933bef914e028f821bf3e083037b (equal to Part A's f3d8276b...)

## Stores (primary file SHA-256), their trees, and the reading read from each (SHA-256 of the .jsonl.gz)
- L-b: store var/datastores/handover-24-lcdm-before.sqlite sha256 67974ab45947bf5d224b1de91635a0988be0ba46816e4234f5f50fabb1ba08a1; written and read at tree before; reading var/handover-24/readings/L-b.jsonl.gz sha256 83fb1a46e8799f36699307124c4660690a34713ee94d6fe898bc5eae37b0ca2a
- L-a: store var/datastores/handover-24-lcdm-after.sqlite sha256 3ffbc5fd0826ee7e44a0a77a4024ea2c23cf2c6c68236713762ddd5a2061dfb2; written and read at tree after; reading var/handover-24/readings/L-a.jsonl.gz sha256 a3aa3df7defd38167431bd0777dcfe28fa1ece4b154d73632098e6adab3cb2b2
- Q-b: store var/datastores/handover-24-qcd-before.sqlite sha256 b767af2456243587d87317204bf23f5d76d61d6e5bc27f590f96d55ac277ca84; written and read at tree before; reading var/handover-24/readings/Q-b.jsonl.gz sha256 a55929a893e1cecb282ae2674e8f58385fb2f9f5c24a16d1a0d39f767d9f0558
- Q-a: store var/datastores/handover-24-qcd-after.sqlite sha256 7f9a7fdf07f5c090d0604c0d8f24c974435054e3f08d4fe6ff769838e5bbbf22; written and read at tree after; reading var/handover-24/readings/Q-a.jsonl.gz sha256 069c6b165f8a679e322a1e8d36c9f0a9ce0d067547a27ea7157f1fd362b6de83
- R35rebuild: store var/datastores/handover-24-r35-rebuild.sqlite sha256 a5d69b02ee427e55667c050ccf6ac644d02d331bb8d77da090eed3aab1fc9f9c; written and read at tree r35; reading var/handover-24/readings/R35rebuild.jsonl.gz sha256 ef7692f329a9d3392c8690a8ce3576108f24784b45f5f2acb1a4cc95c6eec5ed

## Outputs (certification/out/)
- L.txt, L.json, L.exit, L.json.exit, L.classified.txt: --compare of readings L-b (A) and L-a (B), with predictions.md P2's three --pair specs verbatim (compare.sh, 'pairs'); classified by classify_diff.py
- Q.*: the same for Q-b (A) and Q-a (B)
- B-R35.*: --compare of R35rebuild (A) and L-b (B), no --pair
- q3_L.txt, q3_Q.txt: q3_analysis.py on (L-b, L-a) and (Q-b, Q-a); q4_L.txt, q4_Q.txt: q4_pieces.py; qsi_worst_*.txt, qsi_beyond_*.txt; q6_cost.txt; qcd_scope_check.out
- fingerprint_*.txt: runregistrykit store fingerprint (read-only) of each store: the after stores at the after tree (format 8), the before stores and the rebuild at their own tree (format 6, *_at_own_tree.txt); fingerprint_{lcdm-before,qcd-before,r35-rebuild}.txt hold the refusal when the after tree reads a before store (schema)
- readers_L-a.txt, readers_Q-a.txt, readers_status.txt: the six readers of levin-phase-floor 09 on each after store, at the after tree, with store hashes before and after each reader
- lock_*.txt/.out, runregistry_list_final.txt, stores_sha256_*.txt, r35_sha256_before.txt (empty of store files: R35 retired), argv_comparison.txt
