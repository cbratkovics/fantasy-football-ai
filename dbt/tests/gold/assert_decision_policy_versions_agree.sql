-- The legacy API and the panel must agree at the full decision-policy grain.
-- The model contracts enforce key uniqueness. Keep missing sides and null changes visible.
{% set measures = ['recommendation_rate', 'review_rate', 'recommendation_mae', 'review_mae', 'mean_regret', 'hit_rate', 'downside_rate'] %}

select
    coalesce(a.period_key, b.period_key) as period_key,
    coalesce(a.position, b.position) as position,
    coalesce(a.model_version, b.model_version) as model_version,
    coalesce(a.candidate, b.candidate) as candidate,
    coalesce(a.min_floor, b.min_floor) as min_floor
from {{ ref('fct_decision_policy', v=1) }} as a
full outer join {{ ref('fct_decision_policy', v=2) }} as b
    on
        a.season = b.season
        and a.week = b.week
        and a.position = b.position
        and a.model_version = b.model_version
        and a.candidate = b.candidate
        and a.min_floor = b.min_floor
where
    a.season is null or b.season is null
    or a.period_key != b.period_key
    or a.eligible_decisions != b.eligible_decisions
    or a.recommendations != b.recommendations
    or a.reviews != b.reviews
    or a.recommendations_with_outcome != b.recommendations_with_outcome
    {% for metric in measures %}
    or (a.{{ metric }} is null) != (b.{{ metric }} is null)
    or abs(a.{{ metric }} - b.{{ metric }}) > 0.0000000001
    {% endfor %}
    or (b.recommendation_interval_coverage is null) != (b.recommendations_with_outcome = 0)
    or (b.recommendation_within_3_rate is null) != (b.recommendations_with_outcome = 0)
