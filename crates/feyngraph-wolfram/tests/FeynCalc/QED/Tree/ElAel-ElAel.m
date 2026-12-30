$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QED_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"e", "e~"} -> {"e", "e~"}, 0, $FeynGraphModel] /. {
  Parameter["ME"] -> SMP["m_e"],
  Parameter["ee"] -> -SMP["e"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[2, {1}], -F[2, {1}]} -> {F[2, {1}], -F[2, {1}]},
      InsertionLevel -> {Classes},
      Restrictions -> QEDOnly
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True
];

SetMandelstam[s, t, u, p1, p2, -p3, -p4,
  SMP["m_e"], SMP["m_e"], SMP["m_e"], SMP["m_e"]];

ampsq = (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
