from __future__ import annotations

import polars as pl
from processminer import ColumnNames, Process_miner

class Filter:
    def __init__(self, pm:Process_miner, df: pl.DataFrame, column_names: ColumnNames):
        self._df = df
        self._column_names = column_names
        self._pm = pm


    def filter_cases_on_events(
        self,
        events: list[str],
        inverse: bool = False,
    ):
        """Selecteert van een log alle cases waarin minimaal één van de
        opgegeven events voorkomt.

        Args:
            log (pl.DataFrame): Dataframe met event log.
            events (list[str]): Events die aanwezig moeten zijn in een case.
            inverse (bool, optional): Als True worden juist de cases
                geselecteerd waarin geen van de events voorkomt.
            case_id (str, optional): Kolom met case ids.
            event_id (str, optional): Kolom met eventnamen.
            eind_tijd (str, optional): Kolom met timestamps.

        Returns:
            pl.DataFrame: Filtered DataFrame containing matching cases.
        """
        has_matching_event = pl.col(self._column_names.activity).is_in(events).any().over(self._column_names.case_id)
        mask = ~has_matching_event if inverse else has_matching_event
        self._df = self._df.filter(mask)
        return self._pm


    def selecteer_meest_voorkomende_paden(
        log: pl.DataFrame,
        percentage: float,
        vervangende_naam: str | None = None,
    ) -> pl.DataFrame:
        """
        Selecteert de cases met de meest voorkomende paden.

        Als vervangende_naam is opgegeven, worden de overige cases
        niet volledig verwijderd. Alleen hun laatste event blijft
        behouden en krijgt de opgegeven vervangende naam.

        Parameters
        ----------
        log : pl.DataFrame
            Eventlog met de verplichte kolommen:
    - case:concept:name
    - time:timestamp
    - concept:name

        percentage : float
            Percentage cases dat behouden moet blijven op basis
            van de meest voorkomende varianten.

        vervangende_naam : str | None
            Optionele naam voor het laatste event van cases
            waarvan het pad wordt verwijderd.

            Bijvoorbeeld 'Overig'.

            Als None, worden deze cases volledig verwijderd.

        Returns
        -------
        pl.DataFrame
            Gefilterde eventlog.
        """
        if not 0 <= percentage <= 100:
            raise ValueError("percentage moet tussen 0 en 100 liggen.")

        # --------------------------------------------------
        # Maak per case de variant
        # --------------------------------------------------
        gesorteerd = log.sort(
            ["case:concept:name", "time:timestamp"],
            maintain_order=True,
        )

        variants = gesorteerd.group_by("case:concept:name", maintain_order=True).agg(
            pl.col("concept:name").alias("variant")
        )

        # --------------------------------------------------
        # Frequentie van iedere variant
        # --------------------------------------------------
        variant_freq = (
            variants.group_by("variant", maintain_order=True)
            .agg(pl.len().alias("count"))
            .sort("count", descending=True, maintain_order=True)
        )

        # --------------------------------------------------
        # Cumulatief percentage van de cases
        # --------------------------------------------------
        total_cases = variant_freq["count"].sum()
        cum_pcts = (variant_freq["count"].cum_sum() / total_cases).to_list()
        all_variants = variant_freq["variant"].to_list()

        threshold = percentage / 100
        selected_count = sum(1 for pct in cum_pcts if pct <= threshold)

        # Neem ook de eerste variant die over het percentage gaat
        if selected_count < len(all_variants):
            selected_count += 1

        top_variants = all_variants[:selected_count]

        # --------------------------------------------------
        # Bepaal te behouden en te verwijderen cases
        # --------------------------------------------------
        behouden_case_ids = variants.filter(pl.col("variant").is_in(top_variants))[
            "case:concept:name"
        ]

        # --------------------------------------------------
        # Standaard: overige cases volledig verwijderen
        # --------------------------------------------------
        if vervangende_naam is None:
            return log.filter(pl.col("case:concept:name").is_in(behouden_case_ids))

        # --------------------------------------------------
        # Met vervangende naam:
        # behoud laatste event van overige cases
        # --------------------------------------------------
        behouden_events = log.filter(pl.col("case:concept:name").is_in(behouden_case_ids))

        overige_events = gesorteerd.filter(
            ~pl.col("case:concept:name").is_in(behouden_case_ids)
        )

        laatste_events = overige_events.group_by(
            "case:concept:name", maintain_order=True
        ).last().with_columns(pl.lit(vervangende_naam).alias("concept:name"))

        # Zorg dat kolomvolgorde overeenkomt met `log`
        laatste_events = laatste_events.select(log.columns)

        # --------------------------------------------------
        # Combineer en sorteer de resultaten
        # --------------------------------------------------
        filtered_log = pl.concat([behouden_events, laatste_events], how="vertical")

        return filtered_log.sort(
            ["case:concept:name", "time:timestamp"],
            maintain_order=True,
        )


    def filter_cases_on_first_event(
        log: pl.DataFrame,
        events: list[str],
        inverse: bool = False,
    ) -> pl.DataFrame:
        """Selecteert van een log alle cases waarvan de eerste stap wel of niet
        voorkomt in de opgegeven events.

        Andere events die gelijk zijn met de gedefinieerde start-events,
        worden verwijderd omdat die het plaatje alleen maar onduidelijk maken.

        Args:
            log (pl.DataFrame): Log die gefilterd moet worden. Verplichte kolommen:
    - case:concept:name
    - time:timestamp
    - concept:name
            events (list[str]): Gezochte start-events.
            inverse (bool, optional):
                False: selecteer cases waarvan het eerste event in events zit.
                True: selecteer cases waarvan het eerste event niet in events zit.
                Defaults to False.

        Returns:
            pl.DataFrame: Gefilterde log.
        """
        eerste_tijd = pl.col("time:timestamp").min().over("case:concept:name")
        is_matching_first = (pl.col("time:timestamp") == eerste_tijd) & (
            pl.col("concept:name").is_in(events)
        )

        case_matches = is_matching_first.any().over("case:concept:name")
        case_mask = ~case_matches if inverse else case_matches

        filtered_log = log.filter(case_mask)

        if not inverse:
            eerste_tijd_filtered = pl.col("time:timestamp").min().over("case:concept:name")
            non_matching_first = (pl.col("time:timestamp") == eerste_tijd_filtered) & (
                ~pl.col("concept:name").is_in(events)
            )
            filtered_log = filtered_log.filter(~non_matching_first)

        return filtered_log


    def filter_truncate_after_nth_event_vectorized(
        df: pl.DataFrame,
        event_name: str,
        occurrence: int = 1,
        keep_border_event: bool = True,
        case_id: str = "case:concept:name",
        event_id: str = "concept:name",
        eind_tijd: str = "time:timestamp",
    ) -> pl.DataFrame:
        """
        Houd alleen de events t/m de n-de occurrence van event_name.

        Als event_name minder dan `occurrence` keer voorkomt in een case,
        blijft de case ongewijzigd.
        """
        work = df.sort([case_id, eind_tijd], maintain_order=True).with_columns(
            (pl.col(event_id) == event_name)
            .cast(pl.Int64)
            .cum_sum()
            .over(case_id)
            .alias("_event_count")
        )

        work = work.with_columns(
            pl.col("_event_count").max().over(case_id).alias("_max_count")
        )

        enough_occurrences = pl.col("_max_count") >= occurrence
        keep_expr = (~enough_occurrences) | (
            pl.col("_event_count").cum_max().over(case_id) < occurrence
        )

        if keep_border_event:
            keep_expr = keep_expr | (
                (pl.col(event_id) == event_name) & (pl.col("_event_count") == occurrence)
            )

        return work.filter(keep_expr).drop(["_event_count", "_max_count"])


    def filter_truncate_before_nth_event_vectorized(
        df: pl.DataFrame,
        event_name: str,
        occurrence: int = 1,
        keep_border_event: bool = True,
        case_id: str = "case:concept:name",
        event_id: str = "concept:name",
        eind_tijd: str = "time:timestamp",
    ) -> pl.DataFrame:
        """
        Houd alleen de events vanaf de n-de occurrence van event_name,
        geteld vanaf het einde van de case.

        Als event_name minder dan `occurrence` keer voorkomt in een case,
        blijft de case ongewijzigd.
        """
        work = df.sort([case_id, eind_tijd], maintain_order=True).with_columns(
            (pl.col(event_id) == event_name)
            .cast(pl.Int64)
            .cum_sum()
            .over(case_id)
            .alias("_event_count")
        )

        work = work.with_columns(
            pl.col("_event_count").max().over(case_id).alias("_max_count")
        )

        threshold = pl.col("_max_count") - occurrence + 1
        enough_occurrences = pl.col("_max_count") >= occurrence

        truncate_keep = (
            (pl.col("_event_count") >= threshold)
            if keep_border_event
            else (pl.col("_event_count") > threshold)
        )

        keep_expr = (~enough_occurrences) | truncate_keep

        return work.filter(keep_expr).drop(["_event_count", "_max_count"])


    def filter_precedence(
        df: pl.DataFrame,
        antecedents: list[str],
        consequents: list[str],
        inverse: bool = False,
        max_gap: int = -1,
        case_id: str = "case:concept:name",
        event_id: str = "concept:name",
        eind_tijd: str = "time:timestamp",
    ) -> pl.DataFrame:
        """Filter cases according to the specified antecedents and consequents.

        A case matches if at least one antecedent is followed by a consequent.
        max_gap counts only events strictly between those two events.

        Args:
            df (pl.DataFrame): Dataframe with log
            antecedents (list[str]): Antecedents to filter by.
            consequents (list[str]): Consequents to filter by.
            inverse (bool, optional): If True, include cases that do not match
                the criteria. Defaults to False.
            max_gap (int, optional): Maximum number of events allowed between the
                antecedent and consequent. Defaults to -1 (unlimited).
            case_id (str, optional): Column containing case ids.
            event_id (str, optional): Column containing activity names.
            eind_tijd (str, optional): Column containing timestamps.

        Returns:
            pl.DataFrame: Filtered DataFrame containing matching cases.
        """
        ant_set = set(antecedents)
        con_set = set(consequents)

        def _sequence_matches(events: list[str]) -> bool:
            ant_positions = [i for i, ev in enumerate(events) if ev in ant_set]
            con_positions = [i for i, ev in enumerate(events) if ev in con_set]

            for ant_idx in ant_positions:
                for con_idx in con_positions:
                    if con_idx <= ant_idx:
                        continue
                    gap = con_idx - ant_idx - 1
                    if max_gap == -1 or gap <= max_gap:
                        return True
            return False

        matching_case_ids = (
            df.sort(eind_tijd, maintain_order=True)
            .group_by(case_id, maintain_order=True)
            .agg(pl.col(event_id).alias("_events"))
            .filter(
                pl.col("_events").map_elements(_sequence_matches, return_dtype=pl.Boolean)
            )[case_id]
        )

        mask = (
            ~pl.col(case_id).is_in(matching_case_ids)
            if inverse
            else pl.col(case_id).is_in(matching_case_ids)
        )
        return df.filter(mask)


    def filter_nr_of_events(
        df: pl.DataFrame,
        min_events: int = 0,
        max_events: int = 100,
        inverse: bool = False,
        case_id: str = "case:concept:name",
        event_id: str = "concept:name",
        eind_tijd: str = "time:timestamp",
    ) -> pl.DataFrame:
        """Filter cases according to the number of events cases have.

        Args:
            df (pl.DataFrame): Dataframe with log
            min_events (int): minimum number of events a case should have
            max_events (int): maximum number of events a case should have
            inverse (bool, optional): If True, include cases that do not match
                the criteria. Defaults to False.
            case_id (str, optional): Column containing case ids.
            event_id (str, optional): Column containing activity names.
            eind_tijd (str, optional): Column containing timestamps.

        Returns:
            pl.DataFrame: Filtered DataFrame containing matching cases.
        """
        event_count_per_row = pl.len().over(case_id)
        mask = (event_count_per_row >= min_events) & (event_count_per_row <= max_events)

        if inverse:
            mask = ~mask

        return df.filter(mask)


    def filter_by_case_ids(
        df: pl.DataFrame,
        case_ids: list[str],
        inverse: bool = False,
        case_id: str = "case:concept:name",
        event_id: str = "concept:name",
        eind_tijd: str = "time:timestamp",
    ) -> pl.DataFrame:
        """Filter cases by case IDs.

        It keeps only cases whose case_id is in case_ids. When inverse=True,
        it excludes those cases.

        Args:
            df (pl.DataFrame): Dataframe with log.
            case_ids (list[str]): List with case IDs.
            inverse (bool, optional): If True, include cases that do not match
                the criteria. Defaults to False.
            case_id (str, optional): Column containing case ids.
            event_id (str, optional): Column containing activity names.
            eind_tijd (str, optional): Column containing timestamps.

        Returns:
            pl.DataFrame: Filtered DataFrame containing matching cases.
        """
        mask = pl.col(case_id).is_in(case_ids)
        if inverse:
            mask = ~mask
        return df.filter(mask)


    def filter_remove_direct_loops(
        log_in: pl.DataFrame,
        case_id: str = "case:concept:name",
        event_id: str = "concept:name",
        timestamp: str = "time:timestamp",
    ) -> pl.DataFrame:
        """
        Verwijder directe lussen:

        A -> A -> B -> C -> B
        wordt:
        A -> B -> C -> B

        A -> A -> A -> B
        wordt:
        A -> B

        Niet-directe lussen blijven bestaan:
        A -> B -> C -> B
        """
        vorige_event = pl.col(event_id).shift(1).over(case_id)
        keep_expr = vorige_event.is_null() | (pl.col(event_id) != vorige_event)

        # Behoud de oorspronkelijke rijvolgorde van `log_in`, net als `log_in.loc[mask]`
        return (
            log_in.with_row_index("_row_idx")
            .sort([case_id, timestamp], maintain_order=True)
            .with_columns(keep_expr.alias("_keep"))
            .filter(pl.col("_keep"))
            .sort("_row_idx")
            .drop(["_row_idx", "_keep"])
        )


    def filter_select_paths(
        log: pl.DataFrame,
        paths: list[list[str]],
        inverse: bool = False,
        case_id: str = "case:concept:name",
        event_id: str = "concept:name",
        eind_tijd: str = "time:timestamp",
    ) -> pl.DataFrame:
        """Houdt de cases met de gedefinieerde paden over.

        Args:
            log (pl.DataFrame): proceslog
            paths (list[list[str]]): Een lijst van meegegeven paden. Een pad is op zijn beurt een lijst van even_id's
            inverse (bool, optional): Indien True dan worden de meegegeven paden juist verwijderd. Defaults to False.
            case_id (str, optional): Column containing case ids.
            event_id (str, optional): Column containing activity names.
            eind_tijd (str, optional): Column containing timestamps.

        Returns:
            pl.DataFrame: gefilterde proceslog
        """

        def _bevat_pad(variant: list[str], pad: list[str]) -> bool:
            uitgebreide_variant = ["S", *variant, "E"]
            pad_len = len(pad)
            if pad_len > len(uitgebreide_variant):
                return False
            for start in range(len(uitgebreide_variant) - pad_len + 1):
                if uitgebreide_variant[start : start + pad_len] == pad:
                    return True
            return False

        def _variant_matches_any(variant: list[str]) -> bool:
            return any(_bevat_pad(variant, pad) for pad in paths)

        gesorteerd = log.sort([case_id, eind_tijd], maintain_order=True)

        matching_case_ids = (
            gesorteerd.group_by(case_id, maintain_order=True)
            .agg(pl.col(event_id).alias("_variant"))
            .filter(
                pl.col("_variant").map_elements(
                    _variant_matches_any, return_dtype=pl.Boolean
                )
            )[case_id]
        )

        mask = (
            ~pl.col(case_id).is_in(matching_case_ids)
            if inverse
            else pl.col(case_id).is_in(matching_case_ids)
        )
        return gesorteerd.filter(mask)