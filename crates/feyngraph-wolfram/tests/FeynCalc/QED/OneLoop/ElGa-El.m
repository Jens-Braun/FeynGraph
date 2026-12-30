$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QED_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[
  {"e", "A"} -> {"e"},
  1,
  $FeynGraphModel,
  OPIComponents -> 1,
  Tadpoles -> 0
] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["ME"] -> SMP["m_e"]
} // ChangeDimension[#, D] &;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[1, 2 -> 1, ExcludeTopologies -> {Tadpoles, WFCorrections}],
      {F[2, {1}], V[1]} -> {F[2, {1}]},
      InsertionLevel -> {Particles},
      ExcludeParticles -> {S[_], U[_], V[2 | 3], F[1 | 3 | 4], F[2, {2 | 3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3},
  LoopMomenta -> {l1},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True
];

ampReduced = amp //
  FCReplaceMomenta[#, {p3 -> p1 + p2}] & //
  TID[#, l1, ToPaVe -> True, DiracSimplify -> False] & //
  DiracSimplify[#, DiracEquation -> False] &;
ampReducedFA = ampFA //
  FCReplaceMomenta[#, {p3 -> p1 + p2}] & //
  TID[#, l1, ToPaVe -> True, DiracSimplify -> False] & //
  DiracSimplify[#, DiracEquation -> False] &;

If[
  Simplify[ampReduced - ampReducedFA] === 0,
  Exit[10],
  Exit[11]
]
