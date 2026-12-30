$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"d", "u~"} -> {"e-", "ve~"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["MW"] -> SMP["m_W"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[4, {1}], -F[3, {1}]} -> {F[2, {1}], -F[1, {1}]},
      InsertionLevel -> {Classes}
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0, SMP["m_d"] -> 0, SMP["m_e"] -> 0}
];

SetMandelstam[s, t, u, p1, p2, -p3, -p4,
  0, 0, 0, 0];

ampsq = 1/3^2 (amp ComplexConjugate[amp]) //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  FeynAmpDenominatorExplicit;
ampsqFA = 1/3^2 (ampFA ComplexConjugate[ampFA]) //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  FeynAmpDenominatorExplicit;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
