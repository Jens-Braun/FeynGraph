$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"u", "u~"} -> {"a", "a"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"]
} // Rationalize;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], -F[3, {1}]} -> {V[1], V[1]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD"
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

SetMandelstam[s, t, -s - t, p1, p2, -p3, -p4,
  0, 0, 0, 0];

ampsq = 1/2 1/(SUNN^2) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3, p4] & //
  DoPolarizationSums[#, p4, p3] &;
ampsqFA = 1/2 1/(SUNN^2) (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3, p4] & //
  DoPolarizationSums[#, p4, p3] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
