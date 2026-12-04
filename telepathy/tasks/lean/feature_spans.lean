import Lean

open Lean

def sourceSpan (label : String) (stx : Syntax) : Array Json := Id.run do
  let (some start, some stop) := (stx.getPos?, stx.getTailPos?) | return #[]
  return #[Json.arr #[toJson label, toJson start.byteIdx, toJson stop.byteIdx]]

partial def subexpressionSpans (stx : Syntax) : Array Json :=
  stx.getArgs.foldl (fun spans child =>
    let own := if child.getNumArgs > 1 && !child.isOfKind `null then
      sourceSpan "Goal subexpression" child
    else #[]
    spans ++ own ++ subexpressionSpans child) #[]

unsafe def main : IO Unit := do
  enableInitializersExecution
  let env ← importModules #[{ module := `Mathlib }] {} (loadExts := true)
  let stdin ← IO.getStdin
  let statement ← stdin.readToEnd
  let command ← match Parser.runParserCategory env `command (statement ++ "\n  trivial") with
    | .ok syntaxTree => pure syntaxTree
    | .error message => throw (IO.userError message)
  let theoremDecl := command[1]
  unless theoremDecl.getKind == `Lean.Parser.Command.theorem do
    throw (IO.userError "Expected a Lean theorem declaration")
  let signature := theoremDecl[2]
  let goal := signature[1][1]
  let binders := signature[0].getArgs.foldl (fun spans binder =>
    spans ++ sourceSpan "Binder" binder) #[]
  let spans := sourceSpan "Goal" goal ++ binders ++ subexpressionSpans goal
  IO.println (Json.arr spans).compress
