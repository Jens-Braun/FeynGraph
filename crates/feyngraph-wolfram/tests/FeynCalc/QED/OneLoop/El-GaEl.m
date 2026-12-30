$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QED_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

tree = FGFCAmplitude[{"e"} -> {"A", "e"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["ME"] -> SMP["m_e"]
} // ChangeDimension[#, D] &;

amp = FGFCAmplitude[
  {"e"} -> {"A", "e"},
  1,
  $FeynGraphModel,
  Tadpoles -> 0,
  OnShell -> True
] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["ME"] -> SMP["m_e"]
} // ChangeDimension[#, D] &;

treeFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {F[2, {1}]} -> {V[1], F[2, {1}]},
      InsertionLevel -> {Particles},
      ExcludeParticles -> {S[_], U[_], V[2 | 3], F[1 | 3 | 4], F[2, {2 | 3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True
];

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[1, 1 -> 2, ExcludeTopologies -> {Tadpoles, WFCorrections}],
      {F[2, {1}]} -> {V[1], F[2, {1}]},
      InsertionLevel -> {Particles},
      ExcludeParticles -> {S[_], U[_], V[2 | 3], F[1 | 3 | 4], F[2, {2 | 3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  LoopMomenta -> {l1},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True
];

ScalarProduct[p1, p1] = SMP["m_e"]^2;
ScalarProduct[p2, p2] = q2;
ScalarProduct[p3, p3] = SMP["m_e"]^2;
ScalarProduct[p1, p2] = q2/2;
ScalarProduct[p1, p3] = SMP["m_e"]^2 - q2/2;
ScalarProduct[p2, p3] = -q2/2;

ampsq = (amp ComplexConjugate[tree]) //
  DoPolarizationSums[#, p2, 0, VirtualBoson -> True] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  FCReplaceMomenta[#, {p3 -> p1 - p2}] & //
  TID[#, l1, ToPaVe -> True] &;
ampsqFA = (ampFA ComplexConjugate[treeFA]) //
  DoPolarizationSums[#, p2, 0, VirtualBoson -> True] & //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  FCReplaceMomenta[#, {p3 -> p1 - p2}] & //
  TID[#, l1, ToPaVe -> True] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
