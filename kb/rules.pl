% ==============================================================================
% D&D 5e SRD 5.1 Neuro-Symbolic KBS Rule Engine (Rules R1 - R7)
% Loaded alongside RDF/OWL facts exported from kb/dnd5e_srd.ttl.
% Supports three-valued Kleene logic: 'LEGAL', 'ILLEGAL', 'INSUFFICIENT_DATA'.
% ==============================================================================

:- module(dnd5e_rules, [
    reset_kb/0,
    check_multiclass_r1/7,
    check_cast_in_armor_r2_r3/9,
    check_wear_armor_r7/9,
    check_learn_or_prepare_spell_r4/8,
    check_bonus_action_spell_r5/8,
    check_concentration_r6/7,
    check_extra_attack_r7/7,
    effective_armor_proficiencies/3,
    combined_caster_level/2,
    max_spell_level_for_class/3,
    effective_extra_attacks/2
]).

:- use_module(library(lists)).

:- dynamic class_def/1.
:- dynamic class_caster_progression/2.
:- dynamic class_forbids_metal/2.
:- dynamic starting_armor_prof/2.
:- dynamic multiclass_armor_prof/2.
:- dynamic multiclass_prereq_group/3.
:- dynamic extra_attack_grant/3.
:- dynamic armor_item/4.
:- dynamic spell_info/4.
:- dynamic spell_class/2.
:- dynamic caster_slots/2.
:- dynamic rule_ref/2.

reset_kb :-
    retractall(class_def(_)),
    retractall(class_caster_progression(_, _)),
    retractall(class_forbids_metal(_, _)),
    retractall(starting_armor_prof(_, _)),
    retractall(multiclass_armor_prof(_, _)),
    retractall(multiclass_prereq_group(_, _, _)),
    retractall(extra_attack_grant(_, _, _)),
    retractall(armor_item(_, _, _, _)),
    retractall(spell_info(_, _, _, _)),
    retractall(spell_class(_, _)),
    retractall(caster_slots(_, _)),
    retractall(rule_ref(_, _)).

get_citation(RuleKey, Citation) :-
    rule_ref(RuleKey, Citation), !.
get_citation(RuleKey, RuleKey).

% ==============================================================================
% R1: Multiclass Prerequisites with Three-Valued Kleene Logic (CQ1, CQ6)
% ==============================================================================

lookup_score(Ability, Scores, Value) :-
    member(score(Ability, Value), Scores),
    integer(Value), !.
lookup_score(_, _, null).

eval_single_req(req(Ability, MinScore), Scores, true, [], Step) :-
    lookup_score(Ability, Scores, Val),
    integer(Val),
    Val >= MinScore, !,
    format(atom(Step), 'Requirement ~w >= ~w: PASS (has ~w)', [Ability, MinScore, Val]).
eval_single_req(req(Ability, MinScore), Scores, false, [], Step) :-
    lookup_score(Ability, Scores, Val),
    integer(Val),
    Val < MinScore, !,
    format(atom(Step), 'Requirement ~w >= ~w: FAIL (has ~w)', [Ability, MinScore, Val]).
eval_single_req(req(Ability, MinScore), _Scores, unknown, [Ability], Step) :-
    format(atom(Step), 'Requirement ~w >= ~w: UNKNOWN (missing ~w)', [Ability, MinScore, Ability]).

eval_reqs([], _, [], [], []).
eval_reqs([Req|Rest], Scores, [Val|Vals], MissingAll, [Step|Steps]) :-
    eval_single_req(Req, Scores, Val, Miss, Step),
    eval_reqs(Rest, Scores, Vals, MissRest, Steps),
    append(Miss, MissRest, MissingAll).

% Kleene 3-valued AND: False dominates Unknown; all True => True
combine_and(Vals, false) :- member(false, Vals), !.
combine_and(Vals, unknown) :- member(unknown, Vals), !.
combine_and(_, true).

% Kleene 3-valued OR: True dominates Unknown; all False => False
combine_or(Vals, true) :- member(true, Vals), !.
combine_or(Vals, unknown) :- member(unknown, Vals), !.
combine_or(_, false).

eval_class_prereq(Class, Scores, Status, Missing, TraceSteps) :-
    multiclass_prereq_group(Class, Combinator, Reqs), !,
    eval_reqs(Reqs, Scores, Vals, RawMissing, ReqSteps),
    (   Combinator == and -> combine_and(Vals, Status)
    ;   Combinator == or  -> combine_or(Vals, Status)
    ;   Status = unknown
    ),
    (   Status == unknown -> sort(RawMissing, Missing) ; Missing = [] ),
    format(atom(Header), 'R1 check class ~w (~w): ~w', [Class, Combinator, Status]),
    TraceSteps = [Header | ReqSteps].
eval_class_prereq(Class, _Scores, unknown, [unknown_class(Class)], [Step]) :-
    format(atom(Step), 'R1 check class ~w: UNKNOWN class not in SRD 5.1 KB', [Class]).

eval_all_classes([], _, [], [], []).
eval_all_classes([C|Rest], Scores, [St|Sts], MissingAll, TraceAll) :-
    eval_class_prereq(C, Scores, St, Miss, Tr),
    eval_all_classes(Rest, Scores, Sts, MissRest, TrRest),
    append(Miss, MissRest, MissingAll),
    append(Tr, TrRest, TraceAll).

check_multiclass_r1(CurrentClasses, TargetClass, Scores, Verdict, MissingFields, Trace, Citations) :-
    get_citation('R1', CitR1),
    Citations = [CitR1],
    (   TargetClass == null ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [target_class],
        Trace = ['R1: target_class is missing; cannot verify multiclass prerequisites.']
    ;   member(TargetClass, CurrentClasses) ->
        Verdict = 'ILLEGAL',
        MissingFields = [],
        format(atom(DupMsg), 'R1: character already has class ~w; multiclassing requires a new class.', [TargetClass]),
        Trace = [DupMsg]
    ;   append(CurrentClasses, [TargetClass], AllClassesRaw),
        list_to_set(AllClassesRaw, AllClasses),
        eval_all_classes(AllClasses, Scores, Statuses, RawMissing, ClassTraces),
        combine_and(Statuses, CombinedStatus),
        (   CombinedStatus == false ->
            Verdict = 'ILLEGAL',
            MissingFields = [],
            Trace = ClassTraces
        ;   CurrentClasses == [] ->
            sort([current_class | RawMissing], MissingFields),
            Verdict = 'INSUFFICIENT_DATA',
            append(ClassTraces, ['R1: current_class is missing; SRD 5.1 requires checking prerequisites for both existing and new classes.'], Trace)
        ;   CombinedStatus == unknown ->
            Verdict = 'INSUFFICIENT_DATA',
            sort(RawMissing, MissingFields),
            Trace = ClassTraces
        ;   Verdict = 'LEGAL',
            MissingFields = [],
            Trace = ClassTraces
        )
    ).

% ==============================================================================
% R2 & R3: Effective Armor Proficiency & Casting in Armor (CQ2, CQ5, CQ6)
% ==============================================================================

effective_armor_proficiencies(StartingClass, MulticlassList, Profs) :-
    findall(Cat, starting_armor_prof(StartingClass, Cat), StartProfs),
    findall(Cat, (member(MC, MulticlassList), multiclass_armor_prof(MC, Cat)), MultiProfs),
    append(StartProfs, MultiProfs, AllProfs),
    sort(AllProfs, Profs).

% Ontology-driven check using class_forbids_metal/2 (loaded from dnd:forbidsMetalArmor)
has_metal_forbidding_class(StartingClass, MulticlassList, ForbidClass) :-
    (   StartingClass \== null, class_forbids_metal(StartingClass, true) ->
        ForbidClass = StartingClass
    ;   member(C, MulticlassList), class_forbids_metal(C, true) ->
        ForbidClass = C
    ), !.

check_str_penalty(MinStr, StrScore, SideEffects, TraceNote) :-
    integer(MinStr),
    integer(StrScore),
    StrScore < MinStr, !,
    SideEffects = ['speed_penalty_10ft'],
    format(atom(TraceNote), 'Armor STR threshold ~w not met (has ~w): speed reduced by 10 ft (penalty only, not illegal).', [MinStr, StrScore]).
check_str_penalty(_, _, [], none).

check_metal_restriction(StartingClass, MulticlassList, ArmorKey, IsMetal, Status, Missing, Step) :-
    has_metal_forbidding_class(StartingClass, MulticlassList, ForbidClass), !,
    (   IsMetal == true ->
        Status = forbidden,
        Missing = [],
        format(atom(Step), 'R7_druid_metal: class ~w forbids metal armor/shields (~w is made of metal).', [ForbidClass, ArmorKey])
    ;   IsMetal == unknown ->
        Status = unknown_material,
        Missing = [armor_material],
        format(atom(Step), 'R7_druid_metal: class ~w forbids metal armor/shields, but material of ~w is unspecified.', [ForbidClass, ArmorKey])
    ;   Status = ok,
        Missing = [],
        format(atom(Step), 'R7_druid_metal: ~w is non-metal, allowed for class ~w.', [ArmorKey, ForbidClass])
    ).
check_metal_restriction(_, _, _, _, ok, [], none).

append_if_not_none(List, none, List) :- !.
append_if_not_none(List, Item, Out) :- append(List, [Item], Out).

check_cast_in_armor_r2_r3(StartingClass, MulticlassList, ArmorKey, StrScore, Verdict, MissingFields, SideEffects, Trace, Citations) :-
    get_citation('R2', CitR2),
    get_citation('R3', CitR3),
    get_citation('R7_druid_metal', CitR7M),
    (   ArmorKey == null ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [armor],
        SideEffects = [],
        Trace = ['R2/R3: armor is missing; cannot check armor proficiency for spellcasting.'],
        Citations = [CitR2, CitR3]
    ;   \+ armor_item(ArmorKey, _, _, _) ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [known_armor],
        SideEffects = [],
        format(atom(Err), 'R2/R3: armor ~w not found in SRD 5.1 KB.', [ArmorKey]),
        Trace = [Err],
        Citations = [CitR2, CitR3]
    ;   armor_item(ArmorKey, ArmorCat, IsMetal, MinStr),
        check_metal_restriction(StartingClass, MulticlassList, ArmorKey, IsMetal, MetalStatus, MetalMiss, MetalStep),
        (   MetalStatus == forbidden ->
            Verdict = 'ILLEGAL',
            MissingFields = [],
            SideEffects = [],
            Trace = [MetalStep],
            Citations = [CitR7M]
        ;   MetalStatus == unknown_material ->
            Verdict = 'INSUFFICIENT_DATA',
            MissingFields = MetalMiss,
            SideEffects = [],
            Trace = [MetalStep],
            Citations = [CitR7M]
        ;   (   StartingClass == null ->
                (   MulticlassList == [] ->
                    Verdict = 'INSUFFICIENT_DATA',
                    MissingFields = [starting_class],
                    SideEffects = [],
                    Trace = ['R2: character classes are missing.'],
                    Citations = [CitR2, CitR3]
                ;   (   member(MC, MulticlassList), multiclass_armor_prof(MC, ArmorCat) ->
                        check_str_penalty(MinStr, StrScore, SideEffects, StrNote),
                        Verdict = 'LEGAL',
                        MissingFields = [],
                        format(atom(T1), 'R2: class ~w grants ~w proficiency even via multiclass; order does not affect legality.', [MC, ArmorCat]),
                        format(atom(T2), 'R3: proficient with ~w (~w) -> spellcasting is allowed.', [ArmorKey, ArmorCat]),
                        append_if_not_none([T1, T2], MetalStep, TrA),
                        append_if_not_none(TrA, StrNote, Trace),
                        Citations = [CitR2, CitR3]
                    ;   (   member(SC, MulticlassList), starting_armor_prof(SC, ArmorCat) ->
                            Verdict = 'INSUFFICIENT_DATA',
                            MissingFields = [starting_class],
                            SideEffects = [],
                            format(atom(T1), 'R2: ~w (~w) proficiency depends on which class was taken at level 1 (~w grants it only as starting class).', [ArmorKey, ArmorCat, SC]),
                            Trace = [T1],
                            Citations = [CitR2, CitR3]
                        ;   Verdict = 'ILLEGAL',
                            MissingFields = [],
                            SideEffects = [],
                            format(atom(T1), 'R2: none of ~w grants ~w proficiency (neither starting nor multiclass).', [MulticlassList, ArmorCat]),
                            format(atom(T2), 'R3: lacking proficiency with ~w (~w) prevents casting spells.', [ArmorKey, ArmorCat]),
                            Trace = [T1, T2],
                            Citations = [CitR2, CitR3]
                        )
                    )
                )
            ;   effective_armor_proficiencies(StartingClass, MulticlassList, Profs),
                format(atom(T1), 'R2: starting class ~w + multiclass ~w -> effective armor proficiencies: ~w', [StartingClass, MulticlassList, Profs]),
                format(atom(T2), 'Armor ~w belongs to category ~w.', [ArmorKey, ArmorCat]),
                (   member(ArmorCat, Profs) ->
                    check_str_penalty(MinStr, StrScore, SideEffects, StrNote),
                    Verdict = 'LEGAL',
                    MissingFields = [],
                    format(atom(T3), 'R3: character is proficient in ~w -> spellcasting in ~w is LEGAL.', [ArmorCat, ArmorKey]),
                    append_if_not_none([T1, T2, T3], MetalStep, TrA),
                    append_if_not_none(TrA, StrNote, Trace),
                    (   has_metal_forbidding_class(StartingClass, MulticlassList, _) -> Citations = [CitR2, CitR3, CitR7M] ; Citations = [CitR2, CitR3] )
                ;   Verdict = 'ILLEGAL',
                    MissingFields = [],
                    SideEffects = [],
                    format(atom(T3), 'R3: character lacks proficiency in ~w -> cannot cast spells while wearing ~w.', [ArmorCat, ArmorKey]),
                    Trace = [T1, T2, T3],
                    Citations = [CitR2, CitR3]
                )
            )
        )
    ).

% ==============================================================================
% R7 (Armor Wearing / Metal Restriction / Heavy Armor STR check) (CQ5)
% ==============================================================================

check_wear_armor_r7(StartingClass, MulticlassList, ArmorKey, StrScore, Verdict, MissingFields, SideEffects, Trace, Citations) :-
    get_citation('R7_druid_metal', CitR7M),
    get_citation('R2', CitR2),
    (   ArmorKey == null ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [armor],
        SideEffects = [],
        Trace = ['R7: armor is missing.'],
        Citations = [CitR7M]
    ;   \+ armor_item(ArmorKey, _, _, _) ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [known_armor],
        SideEffects = [],
        format(atom(Err), 'R7: armor ~w not found in SRD 5.1 KB.', [ArmorKey]),
        Trace = [Err],
        Citations = [CitR7M]
    ;   armor_item(ArmorKey, ArmorCat, IsMetal, MinStr),
        check_metal_restriction(StartingClass, MulticlassList, ArmorKey, IsMetal, MetalStatus, MetalMiss, MetalStep),
        (   MetalStatus == forbidden ->
            Verdict = 'ILLEGAL',
            MissingFields = [],
            SideEffects = [],
            Trace = [MetalStep],
            Citations = [CitR7M]
        ;   MetalStatus == unknown_material ->
            Verdict = 'INSUFFICIENT_DATA',
            MissingFields = MetalMiss,
            SideEffects = [],
            Trace = [MetalStep],
            Citations = [CitR7M]
        ;   check_str_penalty(MinStr, StrScore, StrSideEffects, StrNote),
            (   StartingClass \== null ->
                effective_armor_proficiencies(StartingClass, MulticlassList, Profs),
                (   member(ArmorCat, Profs) ->
                    ProfSideEffects = [],
                    format(atom(ProfNote), 'R2: character is proficient in ~w (~w).', [ArmorCat, ArmorKey])
                ;   ProfSideEffects = ['non_proficient_disadvantage_no_spells'],
                    format(atom(ProfNote), 'R2: character is NOT proficient in ~w (~w); wearing is physically allowed with disadvantage on STR/DEX checks and no spellcasting.', [ArmorCat, ArmorKey])
                )
            ;   ProfSideEffects = [],
                ProfNote = none
            ),
            append(StrSideEffects, ProfSideEffects, SideEffects),
            Verdict = 'LEGAL',
            MissingFields = [],
            format(atom(BaseNote), 'Wearing ~w (~w) is LEGAL.', [ArmorKey, ArmorCat]),
            append_if_not_none([BaseNote], MetalStep, TrA),
            append_if_not_none(TrA, ProfNote, TrB),
            append_if_not_none(TrB, StrNote, Trace),
            (   has_metal_forbidding_class(StartingClass, MulticlassList, _) -> Citations = [CitR7M, CitR2] ; Citations = [CitR2] )
        )
    ).

% ==============================================================================
% R4: Multiclass Spell Slots vs Per-Class Spell Preparation/Learning (CQ3)
% ==============================================================================

sum_caster_levels([], 0, 0).
sum_caster_levels([cls_lvl(Class, Lvl)|Rest], FullSum, HalfSum) :-
    sum_caster_levels(Rest, FullRest, HalfRest),
    (   integer(Lvl), class_caster_progression(Class, full) ->
        FullSum is FullRest + Lvl, HalfSum = HalfRest
    ;   integer(Lvl), class_caster_progression(Class, half) ->
        FullSum = FullRest, HalfSum is HalfRest + Lvl
    ;   FullSum = FullRest, HalfSum = HalfRest
    ).

combined_caster_level(ClassLevels, CasterLevel) :-
    sum_caster_levels(ClassLevels, FullSum, HalfSum),
    HalfContrib is HalfSum // 2,
    RawCL is FullSum + HalfContrib,
    (RawCL > 20 -> CasterLevel = 20 ; CasterLevel = RawCL).

% Classes that actually have the Spellcasting feature (Paladin/Ranger only from level 2+)
has_spellcasting_feature(cls_lvl(Class, Lvl)) :-
    integer(Lvl),
    (   class_caster_progression(Class, full), Lvl >= 1
    ;   class_caster_progression(Class, half), Lvl >= 2
    ).

spellcasting_classes(ClassLevels, SCList) :-
    include(has_spellcasting_feature, ClassLevels, SCList).

max_spell_level_for_class(Class, Level, MaxSpellLevel) :-
    class_caster_progression(Class, full),
    integer(Level), Level >= 1, !,
    Raw is (Level + 1) // 2,
    (Raw > 9 -> MaxSpellLevel = 9 ; MaxSpellLevel = Raw).
max_spell_level_for_class(Class, Level, MaxSpellLevel) :-
    class_caster_progression(Class, half),
    integer(Level), !,
    (   Level < 2 -> MaxSpellLevel = 0
    ;   Raw is (Level + 3) // 4,
        (Raw > 5 -> MaxSpellLevel = 5 ; MaxSpellLevel = Raw)
    ).
max_spell_level_for_class(Class, Level, MaxSpellLevel) :-
    class_caster_progression(Class, pact),
    integer(Level), Level >= 1, !,
    Raw is (Level + 1) // 2,
    (Raw > 5 -> MaxSpellLevel = 5 ; MaxSpellLevel = Raw).
max_spell_level_for_class(_, _, -1).

highest_slot_level([], 0).
highest_slot_level(Slots, Highest) :-
    highest_slot_level_idx(Slots, 1, 0, Highest).

highest_slot_level_idx([], _, Acc, Acc).
highest_slot_level_idx([Count|Rest], Idx, Acc, Highest) :-
    (Count > 0 -> NextAcc = Idx ; NextAcc = Acc),
    NextIdx is Idx + 1,
    highest_slot_level_idx(Rest, NextIdx, NextAcc, Highest).

% Per SRD 5.1: Multiclass spellcaster slot table applies ONLY when >= 2 classes have Spellcasting.
% Single-class Spellcasting (e.g. Paladin 5 or Paladin 5 / Fighter 1) uses that class's own table.
compute_slot_summary(ClassLevels, HighestSlot, SlotStep) :-
    spellcasting_classes(ClassLevels, SCList),
    length(SCList, NumSC),
    (   NumSC >= 2 ->
        combined_caster_level(ClassLevels, CombinedCL),
        (   CombinedCL > 0, caster_slots(CombinedCL, Slots) ->
            highest_slot_level(Slots, HighestSlot),
            format(atom(SlotStep), 'R4 combined multiclass caster level = ~w (highest spell slot level: ~w). Slots are shared, but known/prepared spells are determined per class individually.', [CombinedCL, HighestSlot])
        ;   HighestSlot = 0,
            SlotStep = 'R4 combined multiclass caster level = 0 (no multiclass spell slots).'
        )
    ;   NumSC =:= 1 ->
        SCList = [cls_lvl(SingleClass, SingleLvl)],
        max_spell_level_for_class(SingleClass, SingleLvl, HighestSlot),
        format(atom(SlotStep), 'R4 single Spellcasting class ~w (level ~w): uses single-class slot progression (highest spell slot level: ~w), not the multiclass slot table.', [SingleClass, SingleLvl, HighestSlot])
    ;   HighestSlot = 0,
        SlotStep = 'R4 no class with the Spellcasting feature (0 standard spell slots).'
    ).

class_can_learn_spell(cls_lvl(Class, Level), SpellKey, SpellLevel, Result, Step) :-
    (   \+ spell_class(SpellKey, Class) ->
        Result = no,
        format(atom(Step), 'Class ~w: ~w is NOT on the ~w spell list.', [Class, SpellKey, Class])
    ;   \+ integer(Level) ->
        Result = unknown,
        format(atom(Step), 'Class ~w: ~w is on spell list, but class level is missing.', [Class, SpellKey])
    ;   SpellLevel =:= 0 ->
        (   (class_caster_progression(Class, full) ; class_caster_progression(Class, pact)), Level >= 1 ->
            Result = yes,
            format(atom(Step), 'Class ~w (level ~w): can learn cantrip ~w.', [Class, Level, SpellKey])
        ;   Result = no,
            format(atom(Step), 'Class ~w (level ~w): does not gain cantrips at this level.', [Class, Level])
        )
    ;   max_spell_level_for_class(Class, Level, MaxSL),
        (   MaxSL >= SpellLevel ->
            Result = yes,
            format(atom(Step), 'Class ~w (level ~w): max learnable/preparable spell level is ~w >= ~w -> PASS.', [Class, Level, MaxSL, SpellLevel])
        ;   Result = no,
            format(atom(Step), 'Class ~w (level ~w): max learnable/preparable spell level is ~w < ~w (~w) -> FAIL.', [Class, Level, MaxSL, SpellLevel, SpellKey])
        )
    ).

eval_spell_across_classes([], _, _, [], []).
eval_spell_across_classes([CL|Rest], SpellKey, SpellLevel, [Res|Ress], [St|Sts]) :-
    class_can_learn_spell(CL, SpellKey, SpellLevel, Res, St),
    eval_spell_across_classes(Rest, SpellKey, SpellLevel, Ress, Sts).

check_learn_or_prepare_spell_r4(ClassLevels, SpellKey, TargetClass, Verdict, MissingFields, SideEffects, Trace, Citations) :-
    get_citation('R4', CitR4),
    Citations = [CitR4],
    (   SpellKey == null ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [spell],
        SideEffects = [],
        Trace = ['R4: spell is missing.']
    ;   \+ spell_info(SpellKey, _, _, _) ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [known_spell],
        SideEffects = [],
        format(atom(Err), 'R4: spell ~w not found in SRD 5.1 KB.', [SpellKey]),
        Trace = [Err]
    ;   ClassLevels == [] ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [class_levels],
        SideEffects = [],
        Trace = ['R4: character class levels are missing.']
    ;   spell_info(SpellKey, SpellLevel, _, _),
        compute_slot_summary(ClassLevels, HighestSlot, SlotStep),
        (   TargetClass \== null, member(cls_lvl(TargetClass, TLvl), ClassLevels) ->
            ClassesToCheck = [cls_lvl(TargetClass, TLvl)]
        ;   ClassesToCheck = ClassLevels
        ),
        eval_spell_across_classes(ClassesToCheck, SpellKey, SpellLevel, Results, ClassSteps),
        (   member(yes, Results) ->
            Verdict = 'LEGAL',
            MissingFields = [],
            SideEffects = [],
            Trace = [SlotStep | ClassSteps]
        ;   member(unknown, Results) ->
            Verdict = 'INSUFFICIENT_DATA',
            MissingFields = [class_level],
            SideEffects = [],
            Trace = [SlotStep | ClassSteps]
        ;   Verdict = 'ILLEGAL',
            MissingFields = [],
            (   HighestSlot >= SpellLevel, SpellLevel > 0 ->
                SideEffects = ['has_higher_slot_for_upcasting_only'],
                format(atom(TrapNote), 'Although character has level-~w spell slots, SRD 5.1 only allows using them for upcasting lower-level known/prepared spells, not learning/preparing ~w.', [HighestSlot, SpellKey]),
                append([SlotStep | ClassSteps], [TrapNote], Trace)
            ;   SideEffects = [],
                Trace = [SlotStep | ClassSteps]
            )
        )
    ).

% ==============================================================================
% R5: Bonus Action Spellcasting & Same-Turn Action Economy (CQ4)
% ==============================================================================

check_bonus_action_spell_r5(FirstSpell, SecondSpell, SameTurn, Verdict, MissingFields, SideEffects, Trace, Citations) :-
    get_citation('R5', CitR5),
    get_citation('R6', CitR6),
    (   (FirstSpell == null ; SecondSpell == null) ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [spells],
        SideEffects = [],
        Trace = ['R5: both spells must be specified to check same-turn spellcasting legality.'],
        Citations = [CitR5]
    ;   (\+ spell_info(FirstSpell, _, _, _) ; \+ spell_info(SecondSpell, _, _, _)) ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [known_spell],
        SideEffects = [],
        format(atom(Err), 'R5: one of (~w, ~w) is not in the SRD 5.1 KB.', [FirstSpell, SecondSpell]),
        Trace = [Err],
        Citations = [CitR5]
    ;   SameTurn == null ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [same_turn],
        SideEffects = [],
        Trace = ['R5: whether both spells are cast on the same turn is not specified (same_turn is missing).'],
        Citations = [CitR5]
    ;   spell_info(FirstSpell, L1, CT1, Conc1),
        spell_info(SecondSpell, L2, CT2, Conc2),
        format(atom(Info1), 'Spell 1: ~w (level ~w, casting time ~w, concentration=~w).', [FirstSpell, L1, CT1, Conc1]),
        format(atom(Info2), 'Spell 2: ~w (level ~w, casting time ~w, concentration=~w).', [SecondSpell, L2, CT2, Conc2]),
        (   SameTurn == false ->
            Verdict = 'LEGAL',
            MissingFields = [],
            (   Conc1 == true, Conc2 == true ->
                format(atom(SE), 'ends_concentration:~w', [FirstSpell]),
                SideEffects = [SE],
                format(atom(CNote), 'R6: both spells require concentration; casting ~w ends ~w.', [SecondSpell, FirstSpell]),
                Trace = [Info1, Info2, 'Different turns: R5 bonus action restriction does not apply.', CNote],
                Citations = [CitR5, CitR6]
            ;   SideEffects = [],
                Trace = [Info1, Info2, 'Different turns: R5 bonus action restriction does not apply.'],
                Citations = [CitR5]
            )
        ;   % SameTurn == true (explicit branches; no permissive catch-all!)
            (   CT1 == '1_bonus_action', CT2 == '1_bonus_action' ->
                Verdict = 'ILLEGAL',
                MissingFields = [],
                SideEffects = [],
                Trace = [Info1, Info2, 'R5: a character only has one bonus action per turn; cannot cast two bonus action spells on the same turn.'],
                Citations = [CitR5]
            ;   CT1 == '1_bonus_action' ->
                (   L2 =:= 0, CT2 == '1_action' ->
                    Verdict = 'LEGAL',
                    MissingFields = [],
                    (   Conc1 == true, Conc2 == true ->
                        format(atom(SE), 'ends_concentration:~w', [FirstSpell]),
                        SideEffects = [SE],
                        Citations = [CitR5, CitR6]
                    ;   SideEffects = [],
                        Citations = [CitR5]
                    ),
                    format(atom(PassNote), 'R5: ~w is a bonus action spell and ~w is a cantrip with casting time 1 action -> LEGAL.', [FirstSpell, SecondSpell]),
                    Trace = [Info1, Info2, PassNote]
                ;   Verdict = 'ILLEGAL',
                    MissingFields = [],
                    SideEffects = [],
                    format(atom(FailNote), 'R5: casting bonus action spell ~w restricts any other spell on the same turn to a cantrip with casting time 1 action; ~w (level ~w, ~w) violates this rule.', [FirstSpell, SecondSpell, L2, CT2]),
                    Trace = [Info1, Info2, FailNote],
                    Citations = [CitR5]
                )
            ;   CT2 == '1_bonus_action' ->
                (   L1 =:= 0, CT1 == '1_action' ->
                    Verdict = 'LEGAL',
                    MissingFields = [],
                    (   Conc1 == true, Conc2 == true ->
                        format(atom(SE), 'ends_concentration:~w', [FirstSpell]),
                        SideEffects = [SE],
                        Citations = [CitR5, CitR6]
                    ;   SideEffects = [],
                        Citations = [CitR5]
                    ),
                    format(atom(PassNote), 'R5: ~w is a bonus action spell and ~w is a cantrip with casting time 1 action (order independent) -> LEGAL.', [SecondSpell, FirstSpell]),
                    Trace = [Info1, Info2, PassNote]
                ;   Verdict = 'ILLEGAL',
                    MissingFields = [],
                    SideEffects = [],
                    format(atom(FailNote), 'R5: bonus action spell rule applies across the whole turn regardless of order; cannot cast ~w (level ~w, ~w) and bonus action spell ~w on the same turn.', [FirstSpell, L1, CT1, SecondSpell]),
                    Trace = [Info1, Info2, FailNote],
                    Citations = [CitR5]
                )
            ;   CT1 == '1_action', CT2 == '1_action' ->
                Verdict = 'ILLEGAL',
                MissingFields = [],
                SideEffects = [],
                Trace = [Info1, Info2, 'R5/Action Economy: a character has only one action per turn (assuming no Action Surge); cannot cast two 1-action spells on the same turn.'],
                Citations = [CitR5]
            ;   CT1 == '1_reaction', CT2 == '1_reaction' ->
                Verdict = 'ILLEGAL',
                MissingFields = [],
                SideEffects = [],
                Trace = [Info1, Info2, 'R5/Action Economy: a character has only one reaction per round; cannot cast two reaction spells on the same turn.'],
                Citations = [CitR5]
            ;   ((CT1 == '1_action', CT2 == '1_reaction') ; (CT1 == '1_reaction', CT2 == '1_action')) ->
                Verdict = 'LEGAL',
                MissingFields = [],
                (   Conc1 == true, Conc2 == true ->
                    format(atom(SE), 'ends_concentration:~w', [FirstSpell]),
                    SideEffects = [SE],
                    Citations = [CitR5, CitR6]
                ;   SideEffects = [],
                    Citations = [CitR5]
                ),
                Trace = [Info1, Info2, 'R5: no bonus action spell was cast and action economy allows 1 action + 1 reaction (when reaction trigger occurs) -> LEGAL.']
            ;   Verdict = 'ILLEGAL',
                MissingFields = [],
                SideEffects = [],
                format(atom(LongNote), 'R5/Action Economy: casting times (~w, ~w) cannot both be completed within a single 6-second turn.', [CT1, CT2]),
                Trace = [Info1, Info2, LongNote],
                Citations = [CitR5]
            )
        )
    ).

% ==============================================================================
% R6: Concentration Rule (CQ4)
% ==============================================================================

check_concentration_r6(ActiveSpell, NewSpell, Verdict, MissingFields, SideEffects, Trace, Citations) :-
    get_citation('R6', CitR6),
    Citations = [CitR6],
    (   (ActiveSpell == null ; NewSpell == null) ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [spells],
        SideEffects = [],
        Trace = ['R6: active concentration spell and new spell must both be specified.']
    ;   (\+ spell_info(ActiveSpell, _, _, _) ; \+ spell_info(NewSpell, _, _, _)) ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [known_spell],
        SideEffects = [],
        format(atom(Err), 'R6: one of (~w, ~w) is not in the SRD 5.1 KB.', [ActiveSpell, NewSpell]),
        Trace = [Err]
    ;   spell_info(ActiveSpell, _, _, ActiveConc),
        spell_info(NewSpell, _, _, NewConc),
        (   ActiveConc == true, NewConc == true ->
            Verdict = 'LEGAL',
            MissingFields = [],
            format(atom(SE), 'ends_concentration:~w', [ActiveSpell]),
            SideEffects = [SE],
            format(atom(T1), 'R6: both ~w and ~w require concentration.', [ActiveSpell, NewSpell]),
            format(atom(T2), 'R6: casting ~w is LEGAL, and concentration on ~w immediately ends.', [NewSpell, ActiveSpell]),
            Trace = [T1, T2]
        ;   ActiveConc == true, NewConc == false ->
            Verdict = 'LEGAL',
            MissingFields = [],
            format(atom(SE), 'maintains_concentration:~w', [ActiveSpell]),
            SideEffects = [SE],
            format(atom(T1), 'R6: ~w does not require concentration; casting it is LEGAL and concentration on ~w continues.', [NewSpell, ActiveSpell]),
            Trace = [T1]
        ;   Verdict = 'LEGAL',
            MissingFields = [],
            SideEffects = [],
            format(atom(T1), 'R6: ~w does not require concentration, so casting ~w causes no concentration conflict -> LEGAL.', [ActiveSpell, NewSpell]),
            Trace = [T1]
        )
    ).

% ==============================================================================
% R7: Non-Stacking Extra Attack with Kleene 3-Valued Bounds (CQ5)
% ==============================================================================

max_attacks_for_class(Class, Level, MaxAtk) :-
    integer(Level),
    findall(Atk, (extra_attack_grant(Class, MinLvl, Atk), Level >= MinLvl), Atks),
    (   Atks == [] -> MaxAtk = 1
    ;   max_list(Atks, MaxAtk)
    ).

% Maximum possible Extra Attack a class could EVER grant at any level (1-20)
class_upper_bound_attacks(Class, UpperAtk) :-
    findall(Atk, extra_attack_grant(Class, _, Atk), Atks),
    (   Atks == [] -> UpperAtk = 1
    ;   max_list(Atks, UpperAtk)
    ).

effective_extra_attacks([], 1).
effective_extra_attacks(ClassLevels, MaxAtk) :-
    findall(A, (member(cls_lvl(C, L), ClassLevels), integer(L), max_attacks_for_class(C, L, A)), As),
    (   As == [] -> MaxAtk = 1
    ;   max_list(As, MaxAtk)
    ).

upper_bound_extra_attacks([], 1).
upper_bound_extra_attacks(ClassLevels, UpperAtk) :-
    findall(A, (
        member(cls_lvl(C, L), ClassLevels),
        (   integer(L) -> max_attacks_for_class(C, L, A)
        ;   class_upper_bound_attacks(C, A)
        )
    ), As),
    (   As == [] -> UpperAtk = 1
    ;   max_list(As, UpperAtk)
    ).

has_missing_level(ClassLevels) :-
    member(cls_lvl(_, L), ClassLevels),
    \+ integer(L), !.

check_extra_attack_r7(ClassLevels, ClaimedAttacks, Verdict, MissingFields, SideEffects, Trace, Citations) :-
    get_citation('R7_extra_attack', CitR7),
    Citations = [CitR7],
    (   ClassLevels == [] ->
        Verdict = 'INSUFFICIENT_DATA',
        MissingFields = [class_levels],
        SideEffects = [],
        Trace = ['R7_extra_attack: character class levels are missing.']
    ;   effective_extra_attacks(ClassLevels, KnownLower),
        upper_bound_extra_attacks(ClassLevels, PossibleUpper),
        (   has_missing_level(ClassLevels) ->
            (   integer(ClaimedAttacks), ClaimedAttacks >= 1, ClaimedAttacks =< KnownLower ->
                Verdict = 'LEGAL',
                MissingFields = [],
                format(atom(MaxSE), 'min_guaranteed_attacks:~w', [KnownLower]),
                SideEffects = [MaxSE],
                format(atom(OkStep), 'R7_extra_attack: Extra Attack does not stack, and known class levels already grant at least ~w attacks >= claimed ~w -> LEGAL regardless of unknown class level.', [KnownLower, ClaimedAttacks]),
                Trace = [OkStep]
            ;   integer(ClaimedAttacks), ClaimedAttacks > PossibleUpper ->
                Verdict = 'ILLEGAL',
                MissingFields = [],
                format(atom(MaxSE), 'max_possible_attacks:~w', [PossibleUpper]),
                SideEffects = [MaxSE],
                format(atom(FailStep), 'R7_extra_attack: Extra Attack does not stack; even at maximum level these classes can grant at most ~w attacks < claimed ~w -> ILLEGAL.', [PossibleUpper, ClaimedAttacks]),
                Trace = [FailStep]
            ;   Verdict = 'INSUFFICIENT_DATA',
                MissingFields = [class_level],
                SideEffects = [],
                format(atom(MissStep), 'R7_extra_attack: known lower bound is ~w attacks and possible upper bound is ~w attacks; missing class_level is needed to decide.', [KnownLower, PossibleUpper]),
                Trace = [MissStep]
            )
        ;   format(atom(BaseStep), 'R7_extra_attack: Extra Attack from multiple classes does NOT stack. Highest single-class grant across ~w is ~w attacks per Attack action.', [ClassLevels, KnownLower]),
            format(atom(MaxSE), 'max_attacks:~w', [KnownLower]),
            (   ClaimedAttacks == null ->
                Verdict = 'LEGAL',
                MissingFields = [],
                SideEffects = [MaxSE],
                Trace = [BaseStep]
            ;   integer(ClaimedAttacks), ClaimedAttacks =< KnownLower, ClaimedAttacks >= 1 ->
                Verdict = 'LEGAL',
                MissingFields = [],
                SideEffects = [MaxSE],
                format(atom(OkStep), 'Claimed ~w attacks <= allowed ~w attacks -> LEGAL.', [ClaimedAttacks, KnownLower]),
                Trace = [BaseStep, OkStep]
            ;   Verdict = 'ILLEGAL',
                MissingFields = [],
                SideEffects = [MaxSE],
                format(atom(FailStep), 'Claimed ~w attacks exceeds allowed ~w attacks -> ILLEGAL.', [ClaimedAttacks, KnownLower]),
                Trace = [BaseStep, FailStep]
            )
        )
    ).
