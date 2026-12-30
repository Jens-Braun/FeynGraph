(* ::Package:: *)

BeginPackage["FeynGraph`"];

(* ----- Public Symbols ----- *)

FGDrawTopologies::usage = "Generate all Feynman topologies for the given setup and draw them in a grid.";
FGDrawDiagrams::usage = "Generate all Feynman diagrams for the given setup and draw them in a grid.";
FGGenerateDiagrams::usage = "Generate all Feynman diagrams for the given setup.";
FGFCAmplitude::usage = "Generate all Feynman diagrams for the given setup and return them as FeynCalc amplitude.";

{Diagram, Leg, Propagator, Vertex};

{
	Model, DrawIndices, Cols,
	OPIComponents, SelfLoops, Tadpoles, OnShell, CouplingPowers, PropagatorCounts, VertexCounts, VertexDegrees,
	CustomFunction
};

Begin["`Private`"];

(* ----- FFI Function Definitions ----- *)

$FeynGraphLibrary = FileNameJoin[{DirectoryName[$InputFileName], "..", "..", "target", "release", "libfeyngraph_wolfram"}];

$DrawTopologies = ForeignFunctionLoad[$FeynGraphLibrary, "feyngraph_wolfram_draw_topologies",
	{
	  "CSizeT",
		"CSizeT",
		"RawPointer"::["CSizeT"], "CSizeT",
		"RawPointer"::["CSizeT"], "CSizeT",
		"CSizeT"
	} -> "RawPointer"::["UnsignedInteger8"]
];

$SelectorArgTypes = {
	"RawPointer"::["CSizeT"], "CSizeT",
	"RawPointer"::["CSizeT"], "CSizeT",
	"RawPointer"::["CSizeT"], "CSizeT",
	"CSizeT",
	"RawPointer"::["OpaqueRawPointer"], "RawPointer"::["CSizeT"], "CSizeT",
	"RawPointer"::["OpaqueRawPointer"], "RawPointer"::["CSizeT"], "CSizeT",
	"RawPointer"::["OpaqueRawPointer"], "CSizeT", "RawPointer"::["CSizeT"], "RawPointer"::["CSizeT"], "CSizeT",
	"RawPointer"::["CSizeT"], "RawPointer"::["CSizeT"], "CSizeT",
	"OpaqueRawPointer"
};

$DrawDiagrams = ForeignFunctionLoad[$FeynGraphLibrary, "feyngraph_wolfram_draw_diagrams",
	Join[
		{
			"RawPointer"::["OpaqueRawPointer"], "CSizeT",
			"RawPointer"::["OpaqueRawPointer"], "CSizeT",
			"CSizeT",
			"OpaqueRawPointer",
			"RawPointer"::["CSizeT"], "CSizeT",
			"CSizeT"
		},
		$SelectorArgTypes
	] -> "RawPointer"::["UnsignedInteger8"]
];

$GenerateDiagrams = ForeignFunctionLoad[$FeynGraphLibrary, "feyngraph_wolfram_generate_diagrams",
	Join[
		{
			"RawPointer"::["OpaqueRawPointer"], "CSizeT",
			"RawPointer"::["OpaqueRawPointer"], "CSizeT",
			"CSizeT",
			"OpaqueRawPointer"
		},
		$SelectorArgTypes
	] -> "RawPointer"::["UnsignedInteger8"]
];

$FCAmplitude = ForeignFunctionLoad[$FeynGraphLibrary, "feyngraph_feyncalc_amplitude",
	Join[
		{
			"RawPointer"::["OpaqueRawPointer"], "CSizeT",
			"RawPointer"::["OpaqueRawPointer"], "CSizeT",
			"CSizeT",
			"OpaqueRawPointer"
		},
		$SelectorArgTypes
	] -> "RawPointer"::["UnsignedInteger8"]
];

$FreeString = ForeignFunctionLoad[$FeynGraphLibrary, "feyngraph_wolfram_free_string",
	{"RawPointer"::["UnsignedInteger8"]} -> "Void"
];

(* ----- Private Variables and Functions ----- *)

$FeynGraphSelectorOptions = {
  OPIComponents -> None,
  SelfLoops -> None,
  Tadpoles -> None,
  OnShell -> False,
  CouplingPowers -> None,
  PropagatorCounts -> None,
  VertexCounts -> None,
  VertexDegrees -> None,
  CustomFunction -> None
};

asList[None] := {};
asList[x_List] := x;
asList[x_] := {x};

expandRules[None] := {};
expandRules[rules_] := Catenate[
	Function[rule, {First[rule], #} & /@ asList[Last[rule]]] /@ If[MatchQ[rules, _Rule], {rules}, Normal[rules]]
];

exportSizes[list_List] := If[list === {},
	{RawPointer[0, "CSizeT"], 0},
	{RawMemoryExport[list, "CSizeT"], Length[list]}
];

exportStrings[list_List] := Module[{ptrs},
	If[list === {},
		{{RawPointer[0, "OpaqueRawPointer"], 0}, {}},
		ptrs = RawMemoryExport /@ list;
		{{RawMemoryExport[ptrs, "OpaqueRawPointer"], Length[list]}, ptrs}
	]
];

exportCustomFunction[None] := OpaqueRawPointer[0];
exportCustomFunction[functions_] := CreateForeignCallback[
	Function[ptr,
		With[{diagram = ToExpression[RawMemoryImport[ptr, "String"]]},
			Switch[And @@ (#[diagram] & /@ asList[functions]), True, 1, False, 0, _, -1]
		]
	],
	{"RawPointer"::["UnsignedInteger8"]} -> "CInt"
];

selectorArgs[opi_, loops_, tadpoles_, onShell_, couplings_, propagators_, vertices_, degrees_, custom_] := Module[
	{couplingPairs, propagatorPairs, vertexPairs, degreePairs, couplingNames, propagatorNames, vertexParticles, args},
	couplingPairs = expandRules[couplings];
	propagatorPairs = expandRules[propagators];
	vertexPairs = expandRules[vertices];
	degreePairs = expandRules[degrees];
	couplingNames = exportStrings[First /@ couplingPairs];
	propagatorNames = exportStrings[First /@ propagatorPairs];
	vertexParticles = exportStrings[Catenate[First /@ vertexPairs]];
	args = Join[
		exportSizes[asList[opi]],
		exportSizes[asList[loops]],
		exportSizes[asList[tadpoles]],
		{If[TrueQ[onShell], 1, 0]},
		{couplingNames[[1, 1]], exportSizes[Last /@ couplingPairs][[1]], couplingNames[[1, 2]]},
		{propagatorNames[[1, 1]], exportSizes[Last /@ propagatorPairs][[1]], propagatorNames[[1, 2]]},
		{
			vertexParticles[[1, 1]], vertexParticles[[1, 2]],
			exportSizes[Length /@ (First /@ vertexPairs)][[1]],
			exportSizes[Last /@ vertexPairs][[1]],
			Length[vertexPairs]
		},
		{
			exportSizes[First /@ degreePairs][[1]],
			exportSizes[Last /@ degreePairs][[1]],
			Length[degreePairs]
		},
		{exportCustomFunction[custom]}
	];
	{args, {couplingNames[[2]], propagatorNames[[2]], vertexParticles[[2]]}}
];

(* ----- Helper Rules ----- *)

Leg[a_Association][key_] := a[key]
Propagator[a_Association][key_] := a[key]
Vertex[a_Association][key_] := a[key]
Diagram[a_Association][key_] := a[key]

(* ----- Mathematica Wrapper Functions ----- *)

Options[FGDrawTopologies] = {VertexDegrees -> {3, 4}, DrawIndices -> None, Cols -> None};
FGDrawTopologies[legs_Integer, loops_Integer, OptionsPattern[]] := ToExpression[
	Module[{model, indices, cols, ins, outs, degrees, ptr, result},
	  degrees = OptionValue[VertexDegrees];
		indices = OptionValue[DrawIndices];
		cols = OptionValue[Cols];
		ptr = $DrawTopologies[
		  legs,
			loops,
			RawMemoryExport[degrees, "CSizeT"], Length[degrees],
			If[indices === None, RawPointer[0, "CSizeT"], RawMemoryExport[indices, "CSizeT"]],
			If[indices === None, 0, Length[indices]],
			If[cols === None, 0, cols]
		];
		result = RawMemoryImport[ptr, "String"];
		$FreeString[ptr];
		result
	]
]

Options[FGDrawDiagrams] = Join[{Model -> None, DrawIndices -> None, Cols -> None}, $FeynGraphSelectorOptions];
FGDrawDiagrams[in_List -> out_List, loops_Integer, OptionsPattern[]] := ToExpression[
	Module[{model, indices, cols, ins, outs, selector, keep, ptr, result},
		model = OptionValue[Model];
		indices = OptionValue[DrawIndices];
		cols = OptionValue[Cols];
		ins = exportStrings[in];
		outs = exportStrings[out];
		{selector, keep} = selectorArgs[
			OptionValue[OPIComponents], OptionValue[SelfLoops], OptionValue[Tadpoles], OptionValue[OnShell],
			OptionValue[CouplingPowers], OptionValue[PropagatorCounts], OptionValue[VertexCounts],
			OptionValue[VertexDegrees], OptionValue[CustomFunction]
		];
		ptr = $DrawDiagrams[
			Sequence @@ First[ins],
			Sequence @@ First[outs],
			loops,
			If[model === None, OpaqueRawPointer[0], RawMemoryExport[ExpandFileName[model]]],
			If[indices === None, RawPointer[0, "CSizeT"], RawMemoryExport[indices, "CSizeT"]],
			If[indices === None, 0, Length[indices]],
			If[cols === None, 0, cols],
			Sequence @@ selector
		];
		result = RawMemoryImport[ptr, "String"];
		$FreeString[ptr];
		result
	]
]

Options[FGGenerateDiagrams] = Join[{Model -> None}, $FeynGraphSelectorOptions];
FGGenerateDiagrams[in_List -> out_List, loops_Integer, OptionsPattern[]] := ToExpression[
	Module[{model, indices, cols, ins, outs, selector, keep, ptr, result},
		model = OptionValue[Model];
		ins = exportStrings[in];
		outs = exportStrings[out];
		{selector, keep} = selectorArgs[
			OptionValue[OPIComponents], OptionValue[SelfLoops], OptionValue[Tadpoles], OptionValue[OnShell],
			OptionValue[CouplingPowers], OptionValue[PropagatorCounts], OptionValue[VertexCounts],
			OptionValue[VertexDegrees], OptionValue[CustomFunction]
		];
		ptr = $GenerateDiagrams[
			Sequence @@ First[ins],
			Sequence @@ First[outs],
			loops,
			If[model === None, OpaqueRawPointer[0], RawMemoryExport[ExpandFileName[model]]],
			Sequence @@ selector
		];
		result = RawMemoryImport[ptr, "String"];
		$FreeString[ptr];
		result
	]
]

Options[FGFCAmplitude] = $FeynGraphSelectorOptions;
FGFCAmplitude[in_List -> out_List, loops_Integer, model_String, OptionsPattern[]] := ToExpression[
	Module[{ins, outs, selector, keep, ptr, result},
		ins = exportStrings[in];
		outs = exportStrings[out];
		{selector, keep} = selectorArgs[
			OptionValue[OPIComponents], OptionValue[SelfLoops], OptionValue[Tadpoles], OptionValue[OnShell],
			OptionValue[CouplingPowers], OptionValue[PropagatorCounts], OptionValue[VertexCounts],
			OptionValue[VertexDegrees], OptionValue[CustomFunction]
		];
		ptr = $FCAmplitude[
			Sequence @@ First[ins],
			Sequence @@ First[outs],
			loops,
			RawMemoryExport[ExpandFileName[model]],
			Sequence @@ selector
		];
		result = RawMemoryImport[ptr, "String"];
		$FreeString[ptr];
		result
	]
]

End[];

EndPackage[];
