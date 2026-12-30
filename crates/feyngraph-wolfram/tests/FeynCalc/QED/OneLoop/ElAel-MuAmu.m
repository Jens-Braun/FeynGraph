$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

excluded = {
  "Z", "W+", "W-", "g", "ghA", "ghA~", "ghZ", "ghZ~", "ghWp", "ghWp~",
  "ghWm", "ghWm~", "ghG", "ghG~", "ve", "ve~", "vm", "vm~", "vt", "vt~",
  "ta-", "ta+", "u", "u~", "c", "c~", "t", "t~", "d", "d~",
  "s", "s~", "b", "b~", "H", "G0", "G+", "G-"
};

tree = FGFCAmplitude[
  {"e-", "e+"} -> {"mu-", "mu+"},
  0,
  $FeynGraphModel,
  PropagatorCounts -> Thread[excluded -> 0]
] /. {
  Parameter["ee"] -> -SMP["e"]
} // ChangeDimension[#, D] &;

amp = FGFCAmplitude[
  {"e-", "e+"} -> {"mu-", "mu+"},
  1,
  $FeynGraphModel,
  Tadpoles -> 0,
  OnShell -> True,
  PropagatorCounts -> Thread[excluded -> 0]
] /. {
  Parameter["ee"] -> -SMP["e"]
} // ChangeDimension[#, D] &;

treeFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[2, {1}], -F[2, {1}]} -> {F[2, {2}], -F[2, {2}]},
      InsertionLevel -> {Particles},
      Restrictions -> QEDOnly,
      ExcludeParticles -> {F[1 | 3 | 4, _], F[2, {3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True,
  FinalSubstitutions -> {SMP["m_e"] -> 0, SMP["m_mu"] -> 0}
];

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[1, 2 -> 2, ExcludeTopologies -> {Tadpoles, WFCorrections}],
      {F[2, {1}], -F[2, {1}]} -> {F[2, {2}], -F[2, {2}]},
      InsertionLevel -> {Particles},
      Restrictions -> QEDOnly,
      ExcludeParticles -> {F[1 | 3 | 4, _], F[2, {3}]}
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
  FinalSubstitutions -> {SMP["m_e"] -> 0, SMP["m_mu"] -> 0}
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
