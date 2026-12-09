// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! [`Analyzer`] and [`AnalyzerRule`]

use std::fmt::Debug;
use std::sync::Arc;

use log::debug;

use datafusion_common::Result;
use datafusion_common::config::ConfigOptions;
use datafusion_common::instant::Instant;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_expr::expr_rewriter::FunctionRewrite;
use datafusion_expr::logical_plan::SetOperation;
use datafusion_expr::{
    BindingFrameId, CorrelationScope, Expr, InvariantLevel, LogicalPlan,
};

use crate::analyzer::resolve_grouping_function::ResolveGroupingFunction;
use crate::analyzer::type_coercion::TypeCoercion;
use crate::top_down_decorrelation::{
    DecorrelateSubqueries, has_aggregate_subqueries, has_correlation,
};
use crate::utils::log_plan;

use self::function_rewrite::ApplyFunctionRewrites;

pub mod function_rewrite;
pub mod resolve_grouping_function;
pub mod type_coercion;

/// [`AnalyzerRule`]s transform [`LogicalPlan`]s in some way to make
/// the plan valid prior to the rest of the DataFusion optimization process.
///
/// `AnalyzerRule`s are different than an [`OptimizerRule`](crate::OptimizerRule)s
/// which must preserve the semantics of the `LogicalPlan`, while computing
/// results in a more optimal way.
///
/// For example, an `AnalyzerRule` may resolve [`Expr`]s into more specific
/// forms such as a subquery reference, or do type coercion to ensure the types
/// of operands are correct.
///
/// Use [`SessionState::add_analyzer_rule`] to register additional
/// `AnalyzerRule`s.
///
/// [`SessionState::add_analyzer_rule`]: https://docs.rs/datafusion/latest/datafusion/execution/session_state/struct.SessionState.html#method.add_analyzer_rule
pub trait AnalyzerRule: Debug {
    /// Rewrite `plan`
    fn analyze(&self, plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan>;

    /// A human readable name for this analyzer rule
    fn name(&self) -> &str;
}

/// Rule-based Analyzer for [`LogicalPlan`]s.
///
/// Applies [`FunctionRewrite`]s and [`AnalyzerRule`]s to transform a
/// [`LogicalPlan`] in preparation for execution.
///
/// For example, the `Analyzer` applies type coercion to ensure the types of
/// operands match the types required by functions.
///
/// # Built-in Analyzer Rules
///
/// The Analyzer first applies any [`FunctionRewrite`]s added with
/// [`Self::add_function_rewrite`].
///
/// The rules are applied in the following order. Note: the list may change
/// between releases.
///
/// | rule (name in EXPLAIN plan) | struct name                 | summary                                                                   |
/// | --------------------------- | --------------------------- | ------------------------------------------------------------------------- |
/// | `resolve_grouping_function` | [`ResolveGroupingFunction`] | Rewrites `GROUPING(...)` into expressions over the internal grouping id.  |
/// | `type_coercion`             | [`TypeCoercion`]            | Adds implicit casts so operators and functions receive valid input types. |
#[derive(Clone, Debug)]
pub struct Analyzer {
    /// Expr --> Function writes to apply prior to analysis passes
    pub function_rewrites: Vec<Arc<dyn FunctionRewrite + Send + Sync>>,
    /// All rules to apply
    pub rules: Vec<Arc<dyn AnalyzerRule + Send + Sync>>,
}

impl Default for Analyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl Analyzer {
    /// Create a new analyzer using the [built-in rules](Self#built-in-analyzer-rules)
    pub fn new() -> Self {
        let rules: Vec<Arc<dyn AnalyzerRule + Send + Sync>> = vec![
            Arc::new(ResolveGroupingFunction::new()),
            Arc::new(TypeCoercion::new()),
        ];
        Self::with_rules(rules)
    }

    /// Create a new analyzer with the given rules
    pub fn with_rules(rules: Vec<Arc<dyn AnalyzerRule + Send + Sync>>) -> Self {
        Self {
            function_rewrites: vec![],
            rules,
        }
    }

    /// Add a function rewrite rule
    pub fn add_function_rewrite(
        &mut self,
        rewrite: Arc<dyn FunctionRewrite + Send + Sync>,
    ) {
        self.function_rewrites.push(rewrite);
    }

    /// return the list of function rewrites in this analyzer
    pub fn function_rewrites(&self) -> &[Arc<dyn FunctionRewrite + Send + Sync>] {
        &self.function_rewrites
    }

    /// Analyze the logical plan by applying analyzer rules, and
    /// do necessary check and fail the invalid plans
    pub fn execute_and_check<F>(
        &self,
        plan: LogicalPlan,
        config: &ConfigOptions,
        mut observer: F,
    ) -> Result<LogicalPlan>
    where
        F: FnMut(&LogicalPlan, &dyn AnalyzerRule),
    {
        // verify the logical plan required invariants at the start, before analyzer
        plan.check_invariants(InvariantLevel::Always)
            .map_err(|e| e.context("Invalid input plan passed to Analyzer"))?;

        let start_time = Instant::now();
        let mut new_plan = plan;

        // Create an analyzer pass that rewrites `Expr`s to function_calls, as
        // appropriate.
        //
        // Note this is run before all other rules since it rewrites based on
        // the argument types (List or Scalar), and TypeCoercion may cast the
        // argument types from Scalar to List.
        let expr_to_function: Option<Arc<dyn AnalyzerRule + Send + Sync>> =
            if self.function_rewrites.is_empty() {
                None
            } else {
                Some(Arc::new(ApplyFunctionRewrites::new(
                    self.function_rewrites.clone(),
                )))
            };
        let grouping = ResolveGroupingFunction::new();
        let missing_grouping_rule = BindingFrameId::has_allocated()
            && !self.rules.iter().any(|rule| rule.name() == grouping.name())
            && has_sql_binding_metadata(&new_plan)?;
        // A partial analyzer (for example the view schema analyzer) can omit the
        // rule that resolves GROUPING against the original grouping keys.
        let grouping_if_required: Option<Arc<dyn AnalyzerRule + Send + Sync>> =
            missing_grouping_rule.then(|| Arc::new(grouping) as Arc<_>);
        let rules = expr_to_function
            .iter()
            .chain(grouping_if_required.iter())
            .chain(self.rules.iter());

        // TODO add common rule executor for Analyzer and Optimizer
        for rule in rules {
            new_plan = rule
                .analyze(new_plan, config)
                .map_err(|e| e.context(rule.name()))?;
            log_plan(rule.name(), &new_plan);
            observer(&new_plan, rule.as_ref());
        }

        if matches!(
            new_plan,
            LogicalPlan::Dml(_) | LogicalPlan::Explain(_) | LogicalPlan::Analyze(_)
        ) {
            new_plan =
                crate::top_down_decorrelation::restore_provider_subqueries(new_plan)?;
        }

        // The option governs newly bound SQL. An existing binding still owns its
        // occurrence when the plan is reused under a different configuration.
        let has_sql_bindings =
            BindingFrameId::has_allocated() && has_sql_binding_metadata(&new_plan)?;
        if has_sql_bindings
            || (config.optimizer.enable_top_down_decorrelation
                && (has_correlation(&new_plan)? || has_aggregate_subqueries(&new_plan)?))
            || new_plan.apply_with_subqueries(|plan| {
                Ok(if SetOperation::from_plan(plan).is_some() {
                    TreeNodeRecursion::Stop
                } else {
                    TreeNodeRecursion::Continue
                })
            })? == TreeNodeRecursion::Stop
        {
            let rule = DecorrelateSubqueries;
            if has_sql_bindings {
                new_plan = prune_inactive_sql_scopes(new_plan)?;
            }
            new_plan = rule
                .analyze(new_plan, config)
                .map_err(|e| e.context(rule.name()))?;
            log_plan(rule.name(), &new_plan);
            observer(&new_plan, &rule);
        }

        // verify at the end, after the last LP analyzer pass, that the plan is executable.
        new_plan
            .check_invariants(InvariantLevel::Executable)
            .map_err(|e| e.context("Invalid (non-executable) plan after Analyzer"))?;

        log_plan("Final analyzed plan", &new_plan);
        debug!("Analyzer took {} ms", start_time.elapsed().as_millis());
        Ok(new_plan)
    }
}

fn has_sql_binding_metadata(plan: &LogicalPlan) -> Result<bool> {
    Ok(plan.apply_with_subqueries(|plan| {
        if CorrelationScope::from_plan(plan).is_some()
            || matches!(plan, LogicalPlan::Subquery(subquery)
                if subquery.outer_ref_columns.iter().any(is_bound_outer_ref))
        {
            return Ok(TreeNodeRecursion::Stop);
        }
        plan.apply_expressions(|expr| {
            Ok(if expr.exists(|expr| Ok(is_bound_outer_ref(expr)))? {
                TreeNodeRecursion::Stop
            } else {
                TreeNodeRecursion::Continue
            })
        })
    })? == TreeNodeRecursion::Stop)
}

fn is_bound_outer_ref(expr: &Expr) -> bool {
    matches!(expr, Expr::BoundOuterReferenceColumn(..))
}

fn prune_inactive_sql_scopes(plan: LogicalPlan) -> Result<LogicalPlan> {
    plan.transform_down_with_subqueries(|plan| {
        let plan = if let Some(scope) = CorrelationScope::from_plan(&plan)
            && !scope.id.is_referenced_by(&scope.body)?
        {
            Transformed::yes((*scope.body).clone())
        } else {
            Transformed::no(plan)
        };

        plan.transform_data(|plan| {
            if let LogicalPlan::Subquery(mut subquery) = plan {
                if !subquery.outer_ref_columns.iter().any(is_bound_outer_ref) {
                    return Ok(Transformed::no(LogicalPlan::Subquery(subquery)));
                }
                // Earlier rules can elide a capture without refreshing the summary.
                let live = subquery.subquery.all_out_ref_exprs();
                subquery
                    .outer_ref_columns
                    .retain(|expr| !is_bound_outer_ref(expr) || live.contains(expr));
                return Ok(Transformed::yes(LogicalPlan::Subquery(subquery)));
            }

            // Expression subqueries use a synthetic Subquery node during traversal.
            // Demote only relational LATERAL wrappers, through their real parent.
            plan.map_children(|child| {
                if let LogicalPlan::Subquery(subquery) = &child
                    && let Some(scope) = CorrelationScope::from_plan(&subquery.subquery)
                    && !scope.id.is_referenced_by(&scope.body)?
                {
                    Ok(Transformed::yes((*scope.body).clone()))
                } else {
                    Ok(Transformed::no(child))
                }
            })
        })
    })
    .map(|plan| plan.data)
}

#[cfg(test)]
mod tests {
    use super::Analyzer;
    use datafusion_common::test_util::documented_rule_names;

    /// Verifies the rule table in the [`Analyzer`] docs matches the rules
    /// (and their order) returned by [`Analyzer::new`]
    #[test]
    fn analyzer_rules_match_documented_order() {
        let rules: Vec<_> = Analyzer::new()
            .rules
            .iter()
            .map(|rule| rule.name().to_string())
            .collect();

        let documented = documented_rule_names(
            include_str!("mod.rs"),
            "/// # Built-in Analyzer Rules",
        );

        assert_eq!(documented, rules);
    }
}
