$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"W-"} -> {"u~", "d"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {V[3]} -> {-F[3, {1}], F[4, {1}]},
      InsertionLevel -> {Classes}
    ]
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0, SMP["m_d"] -> 0}
];

SP[p1] = SMP["m_W"]^2;
SP[p2] = 0;
SP[p3] = 0;
SP[p2, p3] = (SMP["m_W"]^2 - 0^2 - 0^2)/2;
SP[p1, p2] = (SMP["m_W"]^2 + 0^2 - 0^2)/2;
SP[p1, p3] = (SMP["m_W"]^2 - 0^2 + 0^2)/2;

ampsq = (amp ComplexConjugate[amp]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
