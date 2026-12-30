$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QED_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[
  {"e"} -> {"e"},
  1,
  $FeynGraphModel,
  Tadpoles -> 0
] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["ME"] -> SMP["m_e"]
} // ChangeDimension[#, D] &;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[1, 1 -> 1, ExcludeTopologies -> {Tadpoles, WFCorrections}],
      {F[2, {1}]} -> {F[2, {1}]},
      InsertionLevel -> {Particles},
      ExcludeParticles -> {S[_], U[_], V[2 | 3], F[1 | 3 | 4], F[2, {2 | 3}]}
    ],
    PreFactor -> 1
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2},
  LoopMomenta -> {l1},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True
];

ampReduced = amp //
  FCReplaceMomenta[#, {p2 -> p1}] & //
  TID[#, l1, ToPaVe -> True, DiracSimplify -> False] & //
  DiracSimplify[#, DiracEquation -> False] &;
ampReducedFA = ampFA //
  FCReplaceMomenta[#, {p2 -> p1}] & //
  TID[#, l1, ToPaVe -> True, DiracSimplify -> False] & //
  DiracSimplify[#, DiracEquation -> False] &;

If[
  Simplify[ampReduced - ampReducedFA] === 0,
  Exit[10],
  Exit[11]
]
