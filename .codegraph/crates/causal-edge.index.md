# causal-edge

crate: causal-edge
path: crates/causal-edge
workspace: excluded
digest: 4904bb46ae7ac3e2
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on


## Depended on by

- rdep cognitive-shader-driver normal — crates/cognitive-shader-driver/Cargo.toml:237 CONFIRMED
- rdep deepnsm-v2 normal — crates/deepnsm-v2/Cargo.toml:33 CONFIRMED
- rdep grammar-constraints-probe dev — crates/grammar-constraints-probe/Cargo.toml:25 CONFIRMED
- rdep halfka-feature-index normal — crates/halfka-feature-index/Cargo.toml:28 CONFIRMED
- rdep lance-graph dev — crates/lance-graph/Cargo.toml:182 CONFIRMED
- rdep lance-graph-codegraph normal — crates/lance-graph-codegraph/Cargo.toml:19 CONFIRMED
- rdep lance-graph-flow normal optional — crates/lance-graph-flow/Cargo.toml:25 CONFIRMED
- rdep lance-graph-mask-risc dev — crates/lance-graph-mask-risc/Cargo.toml:37 CONFIRMED
- rdep lance-graph-osint normal — crates/lance-graph-osint/Cargo.toml:14 CONFIRMED
- rdep lance-graph-planner normal — crates/lance-graph-planner/Cargo.toml:28 CONFIRMED
- rdep lance-graph-quack dev — crates/lance-graph-quack/Cargo.toml:28 CONFIRMED
- rdep lance-graph-tflite normal — crates/lance-graph-tflite/Cargo.toml:26 CONFIRMED
- rdep lance-graph-thought-git normal — crates/lance-graph-thought-git/Cargo.toml:14 CONFIRMED
- rdep nnue-dr64-probe normal — crates/nnue-dr64-probe/Cargo.toml:21 CONFIRMED
- rdep p64-bridge normal — crates/p64-bridge/Cargo.toml:10 CONFIRMED
- rdep sigma-tier-router normal — crates/sigma-tier-router/Cargo.toml:9 CONFIRMED
- rdep thinking-engine normal — crates/thinking-engine/Cargo.toml:16 CONFIRMED
- rdep virtual-address-lab dev — crates/virtual-address-lab/Cargo.toml:23 CONFIRMED

## Public items

- enum InferenceType [pub] — crates/causal-edge/src/edge.rs:13 CONFIRMED
- fn InferenceType::to_mantissa [pub] — crates/causal-edge/src/edge.rs:67 CONFIRMED
- fn InferenceType::from_mantissa [pub] — crates/causal-edge/src/edge.rs:92 CONFIRMED
- struct CausalEdge64 [pub] — crates/causal-edge/src/edge.rs:175 CONFIRMED
- fn CausalEdge64::to_le_bytes [pub] — crates/causal-edge/src/edge.rs:202 CONFIRMED
- fn CausalEdge64::from_le_bytes [pub] — crates/causal-edge/src/edge.rs:209 CONFIRMED
- const CausalEdge64::ZERO [pub] — crates/causal-edge/src/edge.rs:214 CONFIRMED
- fn CausalEdge64::pack [pub] — crates/causal-edge/src/edge.rs:234 CONFIRMED
- fn CausalEdge64::s_idx [pub] — crates/causal-edge/src/edge.rs:282 CONFIRMED
- fn CausalEdge64::p_idx [pub] — crates/causal-edge/src/edge.rs:288 CONFIRMED
- fn CausalEdge64::o_idx [pub] — crates/causal-edge/src/edge.rs:294 CONFIRMED
- fn CausalEdge64::set_s_idx [pub] — crates/causal-edge/src/edge.rs:300 CONFIRMED
- fn CausalEdge64::set_p_idx [pub] — crates/causal-edge/src/edge.rs:306 CONFIRMED
- fn CausalEdge64::set_o_idx [pub] — crates/causal-edge/src/edge.rs:312 CONFIRMED
- fn CausalEdge64::frequency_u8 [pub] — crates/causal-edge/src/edge.rs:320 CONFIRMED
- fn CausalEdge64::confidence_u8 [pub] — crates/causal-edge/src/edge.rs:326 CONFIRMED
- fn CausalEdge64::frequency [pub] — crates/causal-edge/src/edge.rs:332 CONFIRMED
- fn CausalEdge64::confidence [pub] — crates/causal-edge/src/edge.rs:338 CONFIRMED
- fn CausalEdge64::expectation [pub] — crates/causal-edge/src/edge.rs:344 CONFIRMED
- fn CausalEdge64::evidence_weight [pub] — crates/causal-edge/src/edge.rs:352 CONFIRMED
- fn CausalEdge64::set_frequency_u8 [pub] — crates/causal-edge/src/edge.rs:358 CONFIRMED
- fn CausalEdge64::set_confidence_u8 [pub] — crates/causal-edge/src/edge.rs:364 CONFIRMED
- fn CausalEdge64::set_frequency [pub] — crates/causal-edge/src/edge.rs:370 CONFIRMED
- fn CausalEdge64::set_confidence [pub] — crates/causal-edge/src/edge.rs:376 CONFIRMED
- fn CausalEdge64::causal_mask [pub] — crates/causal-edge/src/edge.rs:384 CONFIRMED
- fn CausalEdge64::set_causal_mask [pub] — crates/causal-edge/src/edge.rs:390 CONFIRMED
- fn CausalEdge64::matches_causal [pub] — crates/causal-edge/src/edge.rs:414 CONFIRMED
- fn CausalEdge64::matches_causal_mask [pub] — crates/causal-edge/src/edge.rs:422 CONFIRMED
- fn CausalEdge64::s_active [pub] — crates/causal-edge/src/edge.rs:428 CONFIRMED
- fn CausalEdge64::p_active [pub] — crates/causal-edge/src/edge.rs:434 CONFIRMED
- fn CausalEdge64::o_active [pub] — crates/causal-edge/src/edge.rs:440 CONFIRMED
- fn CausalEdge64::orientation [pub] — crates/causal-edge/src/edge.rs:448 CONFIRMED
- fn CausalEdge64::set_orientation [pub] — crates/causal-edge/src/edge.rs:454 CONFIRMED
- fn CausalEdge64::inference [pub] — crates/causal-edge/src/edge.rs:469 CONFIRMED
- fn CausalEdge64::inference_type [pub] — crates/causal-edge/src/edge.rs:496 CONFIRMED
- fn CausalEdge64::set_inference [pub] — crates/causal-edge/src/edge.rs:504 CONFIRMED
- fn CausalEdge64::set_inference_type [pub] — crates/causal-edge/src/edge.rs:520 CONFIRMED
- fn CausalEdge64::plasticity [pub] — crates/causal-edge/src/edge.rs:532 CONFIRMED
- fn CausalEdge64::set_plasticity [pub] — crates/causal-edge/src/edge.rs:548 CONFIRMED
- fn CausalEdge64::temporal [pub] — crates/causal-edge/src/edge.rs:578 CONFIRMED
- fn CausalEdge64::set_temporal [pub] — crates/causal-edge/src/edge.rs:595 CONFIRMED
- fn CausalEdge64::causal_distance [pub] — crates/causal-edge/src/edge.rs:613 CONFIRMED
- fn CausalEdge64::forward [pub] — crates/causal-edge/src/edge.rs:648 CONFIRMED
- fn CausalEdge64::deduction [pub] — crates/causal-edge/src/edge.rs:674 CONFIRMED
- fn CausalEdge64::induction [pub] — crates/causal-edge/src/edge.rs:681 CONFIRMED
- fn CausalEdge64::abduction [pub] — crates/causal-edge/src/edge.rs:688 CONFIRMED
- fn CausalEdge64::revision [pub] — crates/causal-edge/src/edge.rs:708 CONFIRMED
- fn CausalEdge64::synthesis [pub] — crates/causal-edge/src/edge.rs:724 CONFIRMED
- fn CausalEdge64::counterfactual [pub] — crates/causal-edge/src/edge.rs:736 CONFIRMED
- fn CausalEdge64::intervention [pub] — crates/causal-edge/src/edge.rs:748 CONFIRMED
- fn CausalEdge64::execute [pub] — crates/causal-edge/src/edge.rs:766 CONFIRMED
- fn CausalEdge64::learn [pub] — crates/causal-edge/src/edge.rs:812 CONFIRMED
- fn CausalEdge64::is_interventional [pub] — crates/causal-edge/src/edge.rs:875 CONFIRMED
- fn CausalEdge64::is_counterfactual [pub] — crates/causal-edge/src/edge.rs:881 CONFIRMED
- fn CausalEdge64::counterfactual_ready [pub] — crates/causal-edge/src/edge.rs:888 CONFIRMED
- fn CausalEdge64::is_frozen [pub] — crates/causal-edge/src/edge.rs:894 CONFIRMED
- fn CausalEdge64::pack_v2 [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:915 CONFIRMED
- fn CausalEdge64::w_slot [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:961 CONFIRMED
- fn CausalEdge64::inference_mantissa [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:975 CONFIRMED
- fn CausalEdge64::inference_direction [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:987 CONFIRMED
- fn CausalEdge64::inference_rule_index [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1000 CONFIRMED
- fn CausalEdge64::truth [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1009 CONFIRMED
- fn CausalEdge64::truth_raw [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1017 CONFIRMED
- fn CausalEdge64::topology [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1034 CONFIRMED
- fn CausalEdge64::spare [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1049 CONFIRMED
- fn CausalEdge64::reasoning_band [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1061 CONFIRMED
- fn CausalEdge64::epistemic_raw5 [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1077 CONFIRMED
- fn CausalEdge64::with_w_slot [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1086 CONFIRMED
- fn CausalEdge64::novelty_wisdom [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1106 CONFIRMED
- fn CausalEdge64::with_novelty_wisdom [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1113 CONFIRMED
- fn CausalEdge64::activation [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1129 CONFIRMED
- fn CausalEdge64::with_activation [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1136 CONFIRMED
- fn CausalEdge64::with_epistemic_raw5 [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1148 CONFIRMED
- fn CausalEdge64::with_truth [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1163 CONFIRMED
- fn CausalEdge64::with_topology [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1182 CONFIRMED
- fn CausalEdge64::with_inference_mantissa [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1192 CONFIRMED
- fn CausalEdge64::with_spare [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1205 CONFIRMED
- fn CausalEdge64::with_reasoning_band [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1238 CONFIRMED
- fn CausalEdge64::with_routing [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1256 CONFIRMED
- fn CausalEdge64::set_w_slot [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1268 CONFIRMED
- fn CausalEdge64::set_truth [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1280 CONFIRMED
- fn CausalEdge64::set_inference_mantissa [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1287 CONFIRMED
- fn CausalEdge64::set_spare [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/edge.rs:1300 CONFIRMED
- fn CausalEdge64::w_slot [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1314 CONFIRMED
- fn CausalEdge64::inference_mantissa [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1318 CONFIRMED
- fn CausalEdge64::inference_direction [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1322 CONFIRMED
- fn CausalEdge64::inference_rule_index [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1326 CONFIRMED
- fn CausalEdge64::truth [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1330 CONFIRMED
- fn CausalEdge64::truth_raw [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1334 CONFIRMED
- fn CausalEdge64::topology [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1340 CONFIRMED
- fn CausalEdge64::spare [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1344 CONFIRMED
- fn CausalEdge64::reasoning_band [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1350 CONFIRMED
- fn CausalEdge64::epistemic_raw5 [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1356 CONFIRMED
- fn CausalEdge64::with_epistemic_raw5 [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1361 CONFIRMED
- fn CausalEdge64::with_w_slot [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1365 CONFIRMED
- fn CausalEdge64::novelty_wisdom [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1369 CONFIRMED
- fn CausalEdge64::with_novelty_wisdom [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1373 CONFIRMED
- fn CausalEdge64::activation [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1377 CONFIRMED
- fn CausalEdge64::with_activation [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1381 CONFIRMED
- fn CausalEdge64::with_truth [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1389 CONFIRMED
- fn CausalEdge64::with_topology [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1393 CONFIRMED
- fn CausalEdge64::with_inference_mantissa [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1397 CONFIRMED
- fn CausalEdge64::with_spare [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1405 CONFIRMED
- fn CausalEdge64::with_reasoning_band [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1413 CONFIRMED
- fn CausalEdge64::with_routing [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1421 CONFIRMED
- fn CausalEdge64::set_w_slot [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1425 CONFIRMED
- fn CausalEdge64::set_truth [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1431 CONFIRMED
- fn CausalEdge64::set_inference_mantissa [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1433 CONFIRMED
- fn CausalEdge64::set_spare [pub] cfg=not(feature="causal-edge-v2-layout") — crates/causal-edge/src/edge.rs:1439 CONFIRMED
- struct CausalEdgeV3 [pub] — crates/causal-edge/src/edge_v3.rs:96 CONFIRMED
- fn CausalEdgeV3::from_v1 [pub] — crates/causal-edge/src/edge_v3.rs:122 CONFIRMED
- fn CausalEdgeV3::from_v1_tail_unstated [pub] — crates/causal-edge/src/edge_v3.rs:181 CONFIRMED
- fn CausalEdgeV3::frequency [pub] — crates/causal-edge/src/edge_v3.rs:189 CONFIRMED
- fn CausalEdgeV3::confidence [pub] — crates/causal-edge/src/edge_v3.rs:194 CONFIRMED
- fn CausalEdgeV3::causal_mask [pub] — crates/causal-edge/src/edge_v3.rs:199 CONFIRMED
- fn CausalEdgeV3::orientation [pub] — crates/causal-edge/src/edge_v3.rs:204 CONFIRMED
- fn CausalEdgeV3::inference_mantissa [pub] — crates/causal-edge/src/edge_v3.rs:214 CONFIRMED
- fn CausalEdgeV3::plasticity [pub] — crates/causal-edge/src/edge_v3.rs:225 CONFIRMED
- fn CausalEdgeV3::w_slot [pub] — crates/causal-edge/src/edge_v3.rs:231 CONFIRMED
- fn CausalEdgeV3::truth_raw [pub] — crates/causal-edge/src/edge_v3.rs:244 CONFIRMED
- fn CausalEdgeV3::spare_raw [pub] — crates/causal-edge/src/edge_v3.rs:251 CONFIRMED
- fn CausalEdgeV3::epistemic_raw5 [pub] — crates/causal-edge/src/edge_v3.rs:261 CONFIRMED
- fn CausalEdgeV3::rehydrate [pub] — crates/causal-edge/src/edge_v3.rs:277 CONFIRMED
- fn CausalEdgeV3::target [pub] — crates/causal-edge/src/edge_v3.rs:301 CONFIRMED
- fn CausalEdgeV3::anaphora [pub] — crates/causal-edge/src/edge_v3.rs:307 CONFIRMED
- fn CausalEdgeV3::set_anaphora [pub] — crates/causal-edge/src/edge_v3.rs:319 CONFIRMED
- fn CausalEdgeV3::temporal [pub] — crates/causal-edge/src/edge_v3.rs:328 CONFIRMED
- fn CausalEdgeV3::set_temporal [pub] — crates/causal-edge/src/edge_v3.rs:334 CONFIRMED
- fn CausalEdgeV3::to_le_bytes [pub] — crates/causal-edge/src/edge_v3.rs:339 CONFIRMED
- fn CausalEdgeV3::from_le_bytes [pub] — crates/causal-edge/src/edge_v3.rs:344 CONFIRMED
- enum Opcode [pub] — crates/causal-edge/src/isa.rs:50 CONFIRMED
- struct Compose [pub] — crates/causal-edge/src/isa.rs:69 CONFIRMED
- enum IsaFault [pub] — crates/causal-edge/src/isa.rs:80 CONFIRMED
- fn IsaFault::unsupported [pub] — crates/causal-edge/src/isa.rs:96 CONFIRMED
- const Opcode::ALL [pub] — crates/causal-edge/src/isa.rs:122 CONFIRMED
- fn Opcode::encoding [pub] — crates/causal-edge/src/isa.rs:132 CONFIRMED
- fn Opcode::decode [pub] — crates/causal-edge/src/isa.rs:150 CONFIRMED
- fn Opcode::decode_v1 [pub] — crates/causal-edge/src/isa.rs:163 CONFIRMED
- fn Opcode::inference_type [pub] — crates/causal-edge/src/isa.rs:176 CONFIRMED
- fn Opcode::truth [pub] — crates/causal-edge/src/isa.rs:192 CONFIRMED
- fn Opcode::truth_code [pub] — crates/causal-edge/src/isa.rs:209 CONFIRMED
- mod truth [pub] — crates/causal-edge/src/isa.rs:228 CONFIRMED
- fn evidence_weight [pub] — crates/causal-edge/src/isa.rs:236 CONFIRMED
- fn deduction [pub] — crates/causal-edge/src/isa.rs:246 CONFIRMED
- fn induction [pub] — crates/causal-edge/src/isa.rs:253 CONFIRMED
- fn abduction [pub] — crates/causal-edge/src/isa.rs:260 CONFIRMED
- fn revision [pub] — crates/causal-edge/src/isa.rs:272 CONFIRMED
- fn synthesis [pub] — crates/causal-edge/src/isa.rs:285 CONFIRMED
- fn pack [pub] — crates/causal-edge/src/isa.rs:292 CONFIRMED
- mod code [pub] — crates/causal-edge/src/isa.rs:304 CONFIRMED
- fn deduction [pub] — crates/causal-edge/src/isa.rs:322 CONFIRMED
- fn induction [pub] — crates/causal-edge/src/isa.rs:332 CONFIRMED
- fn abduction [pub] — crates/causal-edge/src/isa.rs:338 CONFIRMED
- enum Field [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:347 CONFIRMED
- const Field::ALL [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:371 CONFIRMED
- fn Field::span [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:384 CONFIRMED
- fn Field::mask [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:399 CONFIRMED
- fn Field::get [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:405 CONFIRMED
- enum Operand [pub] — crates/causal-edge/src/isa.rs:412 CONFIRMED
- struct Contract [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:427 CONFIRMED
- mod contracts [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:445 CONFIRMED
- const FORWARD [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:451 CONFIRMED
- const LEARN [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:472 CONFIRMED
- const SYLLOGIZE [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:497 CONFIRMED
- const REVISION [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:522 CONFIRMED
- const ALL [pub] cfg=feature="causal-edge-v2-layout" — crates/causal-edge/src/isa.rs:546 CONFIRMED
- const S_SHIFT [pub] — crates/causal-edge/src/layout.rs:8 CONFIRMED
- const P_SHIFT [pub] — crates/causal-edge/src/layout.rs:9 CONFIRMED
- const O_SHIFT [pub] — crates/causal-edge/src/layout.rs:10 CONFIRMED
- const FREQ_SHIFT [pub] — crates/causal-edge/src/layout.rs:11 CONFIRMED
- const CONF_SHIFT [pub] — crates/causal-edge/src/layout.rs:12 CONFIRMED
- const CAUSAL_SHIFT [pub] — crates/causal-edge/src/layout.rs:13 CONFIRMED
- const ORIENT_SHIFT [pub] — crates/causal-edge/src/layout.rs:15 CONFIRMED
- const INFER_SHIFT [pub] — crates/causal-edge/src/layout.rs:27 CONFIRMED
- const BITS4_MASK [pub] — crates/causal-edge/src/layout.rs:30 CONFIRMED
- const INFER_MASK [pub] — crates/causal-edge/src/layout.rs:33 CONFIRMED
- const PLAST_SHIFT [pub] — crates/causal-edge/src/layout.rs:38 CONFIRMED
- const V1_TEMPORAL_SHIFT [pub] — crates/causal-edge/src/layout.rs:50 CONFIRMED
- const W_SHIFT [pub] — crates/causal-edge/src/layout.rs:56 CONFIRMED
- const TRUTH_SHIFT [pub] — crates/causal-edge/src/layout.rs:73 CONFIRMED
- const SPARE_SHIFT [pub] — crates/causal-edge/src/layout.rs:91 CONFIRMED
- const BYTE_MASK [pub] — crates/causal-edge/src/layout.rs:94 CONFIRMED
- const BITS3_MASK [pub] — crates/causal-edge/src/layout.rs:95 CONFIRMED
- const BITS6_MASK [pub] — crates/causal-edge/src/layout.rs:96 CONFIRMED
- const BITS2_MASK [pub] — crates/causal-edge/src/layout.rs:97 CONFIRMED
- const PLAST_MASK [pub] — crates/causal-edge/src/layout.rs:99 CONFIRMED
- const W_MASK [pub] — crates/causal-edge/src/layout.rs:100 CONFIRMED
- const TRUTH_MASK [pub] — crates/causal-edge/src/layout.rs:101 CONFIRMED
- const SPARE_MASK [pub] — crates/causal-edge/src/layout.rs:102 CONFIRMED
- const EPISTEMIC_SHIFT [pub] — crates/causal-edge/src/layout.rs:111 CONFIRMED
- const BITS5_MASK [pub] — crates/causal-edge/src/layout.rs:113 CONFIRMED
- const EPISTEMIC_MASK [pub] — crates/causal-edge/src/layout.rs:115 CONFIRMED
- enum TrustTexture [pub] — crates/causal-edge/src/layout.rs:178 CONFIRMED
- fn TrustTexture::from_bits_2 [pub] — crates/causal-edge/src/layout.rs:193 CONFIRMED
- fn TrustTexture::to_bits_2 [pub] — crates/causal-edge/src/layout.rs:204 CONFIRMED
- enum CausalTopology [pub] — crates/causal-edge/src/layout.rs:278 CONFIRMED
- fn CausalTopology::from_bits_2 [pub] — crates/causal-edge/src/layout.rs:296 CONFIRMED
- fn CausalTopology::to_bits_2 [pub] — crates/causal-edge/src/layout.rs:307 CONFIRMED
- enum ReasoningBand [pub] — crates/causal-edge/src/layout.rs:392 CONFIRMED
- fn ReasoningBand::from_bits_3 [pub] — crates/causal-edge/src/layout.rs:417 CONFIRMED
- truncated (264 total), see symbols.tsv

## Imports from in-scope crates

- none

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n3["causal-edge"]
  n7["cognitive-shader-driver"]
  n12["deepnsm-v2"]
  n26["halfka-feature-index"]
  n43["lance-graph-codegraph"]
  n52["lance-graph-flow"]
  n64["lance-graph-osint"]
  n66["lance-graph-planner"]
  n77["lance-graph-tflite"]
  n78["lance-graph-thought-git"]
  n86["nnue-dr64-probe"]
  n89["p64-bridge"]
  n101["sigma-tier-router"]
  n105["thinking-engine"]
  n7 --> n3
  n12 --> n3
  n26 --> n3
  n43 --> n3
  n52 --> n3
  n64 --> n3
  n66 --> n3
  n77 --> n3
  n78 --> n3
  n86 --> n3
  n89 --> n3
  n101 --> n3
  n105 --> n3
```
