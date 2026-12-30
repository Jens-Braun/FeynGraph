$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QCD_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"G", "G"} -> {"u", "u~"}, 0, $FeynGraphModel] /. {
  Parameter["MU"] -> SMP["m_u"],
  Parameter["gs"] -> -SMP["g_s"]
} /. Polarization[x_, y_] :> Polarization[x, y, Transversality -> True] //
  DiracSimplify;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {V[5], V[5]} -> {F[3, {1}], -F[3, {1}]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD"
    ]
  ],
  IncomingMomenta -> {p1, p2},
  OutgoingMomenta -> {p3, p4},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  Contract -> True,
  TransversePolarizationVectors -> {p1, p2},
  DropSumOver -> True
] // DiracSimplify;

SetMandelstam[s, t, 2 SMP["m_u"]^2 - s - t, p1, p2, -p3, -p4,
  0, 0, SMP["m_u"], SMP["m_u"]];

ampsq = 1/((SUNN^2 - 1)^2) (amp ComplexConjugate[amp]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p1, p2, ExtraFactor -> 1/2] & //
  DoPolarizationSums[#, p2, p1, ExtraFactor -> 1/2] & //
  FermionSpinSum //
  DiracSimplify;
ampsqFA = 1/((SUNN^2 - 1)^2) (ampFA ComplexConjugate[ampFA]) //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p1, p2, ExtraFactor -> 1/2] & //
  DoPolarizationSums[#, p2, p1, ExtraFactor -> 1/2] & //
  FermionSpinSum //
  DiracSimplify;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
