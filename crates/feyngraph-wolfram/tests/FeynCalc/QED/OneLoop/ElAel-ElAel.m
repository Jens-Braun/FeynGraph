$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QED_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

tree = FGFCAmplitude[{"e", "e~"} -> {"e", "e~"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["ME"] -> 0
} // ChangeDimension[#, D] &;

amp = FGFCAmplitude[
  {"e", "e~"} -> {"e", "e~"},
  1,
  $FeynGraphModel,
  Tadpoles -> 0,
  OnShell -> True
] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["ME"] -> 0
} // ChangeDimension[#, D] &;

treeFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[2, {1}], -F[2, {1}]} -> {F[2, {1}], -F[2, {1}]},
      InsertionLevel -> {Particles},
      Restrictions -> QEDOnly,
      ExcludeParticles -> {F[1 | 3 | 4, _], F[2, {2 | 3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True,
  FinalSubstitutions -> {SMP["m_e"] -> 0}
];

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[1, 2 -> 2, ExcludeTopologies -> {Tadpoles, WFCorrections}],
      {F[2, {1}], -F[2, {1}]} -> {F[2, {1}], -F[2, {1}]},
      InsertionLevel -> {Particles},
      Restrictions -> QEDOnly,
      ExcludeParticles -> {F[1 | 3 | 4, _], F[2, {2 | 3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  LoopMomenta -> {l1},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True,
  FinalSubstitutions -> {SMP["m_e"] -> 0}
];

SetMandelstam[s, t, -s - t, p1, p2, -p3, -p4,
  0, 0, 0, 0];

ampsq = (amp ComplexConjugate[tree]) //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  FCReplaceMomenta[#, {p4 -> p1 + p2 - p3}] & //
  TID[#, l1, ToPaVe -> True] &;
ampsqFA = (ampFA ComplexConjugate[treeFA]) //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  FCReplaceMomenta[#, {p4 -> p1 + p2 - p3}] & //
  TID[#, l1, ToPaVe -> True] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
