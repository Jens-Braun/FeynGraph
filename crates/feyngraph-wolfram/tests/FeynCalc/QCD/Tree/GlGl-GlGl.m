$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/QCD_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"G", "G"} -> {"G", "G"}, 0, $FeynGraphModel] /. {
  Parameter["gs"] -> -SMP["g_s"]
} /. Polarization[x_, y_] :> Polarization[x, y, Transversality -> True] //
  Contract;

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 2 -> 2],
      {V[5], V[5]} -> {V[5], V[5]},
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
  TransversePolarizationVectors -> {p1, p2, p3, p4},
  DropSumOver -> True
];

gauge = Pair[Momentum[a_], Momentum[Polarization[b_, __]]] /;
  MemberQ[{{p1, p2}, {p2, p1}, {p3, p4}, {p4, p3}}, {a, b}] -> 0;

SetMandelstam[s, t, -s - t, p1, p2, -p3, -p4,
  0, 0, 0, 0];

ampsq = 1/((SUNN^2 - 1)^2) (# ComplexConjugate[#] &)[ExpandScalarProduct[FCI[amp]] /. gauge] //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p1, p2] & //
  DoPolarizationSums[#, p2, p1] & //
  DoPolarizationSums[#, p3, p4] & //
  DoPolarizationSums[#, p4, p3] &;
ampsqFA = 1/((SUNN^2 - 1)^2) (# ComplexConjugate[#] &)[ExpandScalarProduct[FCI[ampFA]] /. gauge] //
  FeynAmpDenominatorExplicit //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p1, p2] & //
  DoPolarizationSums[#, p2, p1] & //
  DoPolarizationSums[#, p3, p4] & //
  DoPolarizationSums[#, p4, p3] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
