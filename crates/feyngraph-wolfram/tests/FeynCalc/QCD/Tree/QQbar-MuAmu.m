$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[
  {"u", "u~"} -> {"mu-", "mu+"},
  0,
  $FeynGraphModel,
  PropagatorCounts -> {"Z" -> 0}
] /. {
  Parameter["ee"] -> -SMP["e"]
} // Rationalize;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[3, {1}], -F[3, {1}]} -> {F[2, {2}], -F[2, {2}]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD",
      ExcludeParticles -> {S[_], V[2]}
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0, SMP["m_mu"] -> 0}
];

SetMandelstam[s, t, -s - t, p1, p2, -p3, -p4,
  0, 0, 0, 0];

ampsq = 1/(SUNN^2) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;
ampsqFA = 1/(SUNN^2) (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
