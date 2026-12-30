$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[
  {"e-", "e+"} -> {"mu-", "mu+"},
  0,
  $FeynGraphModel,
  PropagatorCounts -> {"Z" -> 0}
] /. {
  Parameter["ee"] -> -SMP["e"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {F[2, {1}], -F[2, {1}]} -> {F[2, {2}], -F[2, {2}]},
      InsertionLevel -> {Classes},
      Restrictions -> QEDOnly
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  FinalSubstitutions -> {SMP["m_e"] -> 0, SMP["m_mu"] -> 0}
];

ampPol = FCI[amp] /. {
  Spinor[-Momentum[p4], r__] :> GA[6] . Spinor[-Momentum[p4], r],
  Spinor[Momentum[p3], r__] :> Spinor[Momentum[p3], r] . GA[7],
  Spinor[Momentum[p1], r__] :> GA[6] . Spinor[Momentum[p1], r],
  Spinor[-Momentum[p2], r__] :> Spinor[Momentum[p2], r] . GA[7]
};
ampPolFA = FCI[ampFA] /. {
  Spinor[-Momentum[p4], r__] :> GA[6] . Spinor[-Momentum[p4], r],
  Spinor[Momentum[p3], r__] :> Spinor[Momentum[p3], r] . GA[7],
  Spinor[Momentum[p1], r__] :> GA[6] . Spinor[Momentum[p1], r],
  Spinor[-Momentum[p2], r__] :> Spinor[Momentum[p2], r] . GA[7]
};

SetMandelstam[s, t, u, p1, p2, -p3, -p4,
  0, 0, 0, 0];

ampsq = (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum[#, ExtraFactor -> 1/2^2] & //
  DiracSimplify;

ampsqPol = (ampPol ComplexConjugate[ampPol]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum //
  DiracSimplify;
ampsqPolFA = (ampPolFA ComplexConjugate[ampPolFA]) //
  FeynAmpDenominatorExplicit //
  FermionSpinSum //
  DiracSimplify;

If[
  Simplify[ampsq - ampsqFA] === 0 &&
    Simplify[ampsqPol - ampsqPolFA] === 0,
  Exit[10],
  Exit[11]
]
