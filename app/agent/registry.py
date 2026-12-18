"""The tools the agent is given."""

from app.agent import (
    availability_tools,
    calendar_tools,
    course_tools,
    create_tools,
    deadline_tools,
    grade_tools,
    grading_tools,
    pending_actions,
    search_tools,
    syllabus_tools,
    update_tools,
)
from app.agent.tools import ToolRegistry


def default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            calendar_tools.LIST_EVENTS,
            calendar_tools.SEARCH_EVENTS,
            availability_tools.FIND_FREE_TIME,
            create_tools.CREATE_EVENT,
            update_tools.UPDATE_EVENT,
            deadline_tools.GET_DEADLINES,
            deadline_tools.ADD_DEADLINE,
            deadline_tools.UPDATE_DEADLINE,
            deadline_tools.REMOVE_DEADLINE,
            pending_actions.PROPOSE_ACTION,
            pending_actions.CONFIRM_ACTION,
            pending_actions.CANCEL_ACTION,
            syllabus_tools.ASSIGN_SYLLABUS_COURSE,
            syllabus_tools.SET_TERM_START,
            search_tools.SEARCH_SYLLABUS,
            grading_tools.GET_GRADING_SCHEME,
            grading_tools.SET_GRADING_SCHEME,
            grading_tools.SET_GRADING_SCALE,
            grade_tools.RECORD_GRADE,
            grade_tools.REMOVE_GRADE,
            grade_tools.CALCULATE_NEEDED_SCORE,
            course_tools.KEEP_COURSE,
        ]
    )
